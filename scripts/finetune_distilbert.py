"""Fine-tune DistilBERT for three-class tweet sentiment (optional; CPU about 1.5–2 hours).

The main notebook reads the files this script writes to ``results/distilbert/``; they are committed to the
repository, so the notebook runs without this script. Run it to reproduce the transformer results:

    python scripts/finetune_distilbert.py              # full run
    python scripts/finetune_distilbert.py --quick      # 2-minute smoke test on a small sample (writes nothing)

Design (kept consistent with the classical models in the notebook):
* Same cleaned data and the same train/test split (``sentiment.data``). Light normalization only
  (``normalize``: URLs → "http", mentions → "@user", HTML entities decoded): the WordPiece tokenizer
  handles the rest, and aggressive cleaning would remove words the pretrained model can use.
* Phase 1 (choose the number of epochs): train on CV folds 1–4 of the training set and evaluate on fold 0
  after every epoch; the epoch with the highest validation macro-F1 is chosen. The test set is not used.
* Phase 2 (final model): retrain from the pretrained weights on the whole training set for the chosen
  number of epochs, then predict the test set once.
* Optimizer (Week 7): mini-batch AdamW (Loshchilov & Hutter, 2019), learning rate 3e-5 with linear warm-up
  over the first 10% of steps and linear decay to 0, weight decay 0.01, gradient-norm clipping at 1.0,
  batch size 32. These are within the ranges recommended for BERT fine-tuning (Devlin et al., 2019).
  The loss (cross-entropy over about 66 million weights) is non-convex, so the result depends on the
  seed and the learning-rate schedule; the training curve is saved for inspection.

Results are deterministic for a given machine and library versions (fixed seeds, deterministic
algorithms); on other hardware, floating-point differences can change a few predictions.

Interruptions: after every epoch the model, optimizer, scheduler and random-number states are saved to
``.cache/distilbert_ckpt/``; running the script again with the same settings resumes from the last completed
epoch (and skips phase 1 if it has finished), giving the same result as an uninterrupted run. Use ``--restart``
to ignore saved checkpoints. They are deleted after a successful run.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentiment.config import (
    LABEL_TO_ID,
    LABELS,
    RESULTS_DIR,
    SEED,
    TRANSFORMER_MODEL,
    TRANSFORMER_REVISION,
)  # noqa: E402
from sentiment.data import load_analysis_data  # noqa: E402
from sentiment.evaluate import classification_metrics  # noqa: E402
from sentiment.preprocess import normalize  # noqa: E402

OUT_DIR = RESULTS_DIR / "distilbert"
CKPT_DIR = ROOT / ".cache" / "distilbert_ckpt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def encode(tokenizer, texts, max_length):
    return tokenizer([normalize(t) for t in texts], truncation=True, max_length=max_length)


def make_loader(enc, labels, batch_size, shuffle, seed, collator):
    items = [
        {
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            **({"labels": int(labels[i])} if labels is not None else {}),
        }
        for i in range(len(enc["input_ids"]))
    ]
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(items, batch_size=batch_size, shuffle=shuffle, generator=gen, collate_fn=collator)
    loader.shuffle_generator = gen  # kept so its state can be checkpointed
    return loader


def run_key(args) -> dict:
    """Settings that must match for a checkpoint to be reused."""
    return {k: v for k, v in vars(args).items() if k not in ("threads", "restart")}


@torch.no_grad()
def predict(model, loader):
    """Return (mean loss or nan, class probabilities)."""
    model.eval()
    losses, probs = [], []
    for batch in loader:
        out = model(**batch)
        if "labels" in batch:
            losses.append(out.loss.item() * len(batch["input_ids"]))
        probs.append(torch.softmax(out.logits, dim=-1).numpy())
    probs = np.concatenate(probs)
    return (sum(losses) / len(probs) if losses else float("nan")), probs


def train(args, train_texts, train_y, epochs, eval_sets=None, log_every=20, phase="select"):
    """Fine-tune from the pretrained weights. ``eval_sets``: {name: (texts, y)} evaluated after each epoch.

    Returns (model, tokenizer, collator, epoch_history, step_history, best) where best = {"f1", "epoch"}.
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL, revision=TRANSFORMER_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_MODEL,
        revision=TRANSFORMER_REVISION,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,
    )
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = make_loader(
        encode(tokenizer, train_texts, args.max_length), train_y, args.batch_size, True, args.seed, collator
    )
    eval_loaders = {
        name: (make_loader(encode(tokenizer, t, args.max_length), y, 128, False, args.seed, collator), y)
        for name, (t, y) in (eval_sets or {}).items()
    }

    # Weight decay is skipped for biases and the embedding LayerNorm weight. DistilBERT names its other layer
    # norms sa_layer_norm / output_layer_norm, so their weights are decayed too (as in the reported run).
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
            "weight_decay": args.weight_decay,
        },
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)

    epoch_hist, step_hist, best = [], [], {"f1": -1.0, "epoch": None}
    step, t0, start_epoch = 0, time.time(), 1
    ckpt_path = CKPT_DIR / f"{phase}.pt"
    if ckpt_path.exists() and not args.quick:
        ck = torch.load(ckpt_path, weights_only=False)
        if ck["key"] == run_key(args) and ck["epochs"] == epochs:
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            train_loader.shuffle_generator.set_state(ck["shuffle_rng"])
            torch.set_rng_state(ck["torch_rng"])
            np.random.set_state(ck["numpy_rng"])
            random.setstate(ck["python_rng"])
            epoch_hist, step_hist, best, step = ck["epoch_hist"], ck["step_hist"], ck["best"], ck["step"]
            start_epoch = ck["epoch"] + 1
            t0 -= ck["elapsed_s"]
            print(f"[{phase}] resumed from checkpoint after epoch {ck['epoch']}", flush=True)
        else:
            print(f"[{phase}] checkpoint has different settings; starting from scratch", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running += out.loss.item() * len(batch["input_ids"])
            seen += len(batch["input_ids"])
            if step % log_every == 0:
                step_hist.append(
                    {
                        "phase": phase,
                        "step": step,
                        "epoch": step / len(train_loader),
                        "train_loss": out.loss.item(),
                        "lr": scheduler.get_last_lr()[0],
                    }
                )
                print(
                    f"[{phase}] epoch {epoch} step {step}/{total_steps} loss {out.loss.item():.4f} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
        row = {"phase": phase, "epoch": epoch, "train_loss": running / seen, "elapsed_s": time.time() - t0}
        for name, (loader, y) in eval_loaders.items():
            loss, probs = predict(model, loader)
            pred = [LABELS[i] for i in probs.argmax(1)]
            m = classification_metrics([LABELS[i] for i in y], pred)
            row.update({f"{name}_loss": loss, f"{name}_macro_f1": m["macro_f1"], f"{name}_accuracy": m["accuracy"]})
            if name == "val" and m["macro_f1"] > best["f1"]:
                best = {"f1": m["macro_f1"], "epoch": epoch}
        epoch_hist.append(row)
        print(json.dumps(row), flush=True)
        if not args.quick:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save(
                {
                    "key": run_key(args),
                    "epochs": epochs,
                    "epoch": epoch,
                    "step": step,
                    "elapsed_s": time.time() - t0,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "shuffle_rng": train_loader.shuffle_generator.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(),
                    "epoch_hist": epoch_hist,
                    "step_hist": step_hist,
                    "best": best,
                },
                tmp,
            )
            tmp.replace(ckpt_path)  # atomic: a crash mid-save keeps the previous checkpoint
    return model, tokenizer, collator, epoch_hist, step_hist, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=4, help="maximum epochs tried in phase 1")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128, help="token limit (no tweet reaches it)")
    ap.add_argument("--warmup", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="smoke test on 600 tweets, 1 epoch; writes nothing")
    ap.add_argument("--restart", action="store_true", help="ignore saved checkpoints and start from scratch")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    df, _, _ = load_analysis_data()
    train_df, test_df = df[df.split == "train"], df[df.split == "test"]
    if args.quick:
        train_df = train_df.sample(600, random_state=args.seed)
        test_df = test_df.sample(200, random_state=args.seed)
        args.epochs = 1
    y_of = lambda d: d["airline_sentiment"].map(LABEL_TO_ID).to_numpy()  # noqa: E731
    fit_df, val_df = train_df[train_df.cv_fold != 0], train_df[train_df.cv_fold == 0]
    start = time.time()

    if args.restart and CKPT_DIR.exists():
        import shutil

        shutil.rmtree(CKPT_DIR)

    # Phase 1: choose the number of epochs on validation fold 0 (test set untouched).
    phase1_file = CKPT_DIR / "phase1_done.json"
    if phase1_file.exists() and not args.quick and json.loads(phase1_file.read_text())["key"] == run_key(args):
        saved = json.loads(phase1_file.read_text())
        hist1, steps1, best = saved["hist"], saved["steps"], saved["best"]
        print(f"Phase 1 already finished (checkpoint); chosen epochs {best['epoch']}", flush=True)
    else:
        model1, _, _, hist1, steps1, best = train(
            args,
            fit_df.text.tolist(),
            y_of(fit_df),
            args.epochs,
            eval_sets={"val": (val_df.text.tolist(), y_of(val_df))},
            phase="select",
        )
        del model1
        if not args.quick:
            phase1_file.write_text(
                json.dumps({"key": run_key(args), "hist": hist1, "steps": steps1, "best": best}, default=float)
            )
            (CKPT_DIR / "select.pt").unlink(missing_ok=True)
    n_epochs = best["epoch"]
    print(f"Chosen number of epochs: {n_epochs} (validation macro-F1 {best['f1']:.4f})", flush=True)

    # Phase 2: refit on the whole training set for the chosen number of epochs, then predict the test set.
    model, tokenizer, collator, hist2, steps2, _ = train(
        args, train_df.text.tolist(), y_of(train_df), n_epochs, phase="final"
    )
    test_loader = make_loader(
        encode(tokenizer, test_df.text.tolist(), args.max_length), None, 128, False, args.seed, collator
    )
    _, probs = predict(model, test_loader)
    pred = [LABELS[i] for i in probs.argmax(1)]
    metrics = classification_metrics(test_df.airline_sentiment.tolist(), pred)
    print("Test:", json.dumps({k: v for k, v in metrics.items() if k != "per_class"}), flush=True)
    if args.quick:
        print("Quick run finished; nothing written.")
        return

    lengths = [len(x) for x in encode(tokenizer, df.text.tolist(), 512)["input_ids"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist1 + hist2).to_csv(OUT_DIR / "history_epochs.csv", index=False)
    pd.DataFrame(steps1 + steps2).to_csv(OUT_DIR / "history_steps.csv", index=False)
    pd.DataFrame(
        {
            "tweet_id": test_df.tweet_id.to_numpy(),
            "true": test_df.airline_sentiment.to_numpy(),
            "pred": pred,
            **{f"p_{lab}": probs[:, i] for i, lab in enumerate(LABELS)},
        }
    ).to_csv(OUT_DIR / "test_predictions.csv", index=False)
    import transformers

    summary = {
        "model": TRANSFORMER_MODEL,
        "chosen_epochs": n_epochs,
        "val_macro_f1_at_chosen_epoch": best["f1"],
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("quick", "threads", "restart")},
        "n_train_phase1": len(fit_df),
        "n_val_phase1": len(val_df),
        "n_train_final": len(train_df),
        "n_test": len(test_df),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "token_length_max": int(max(lengths)),
        "token_length_p99": float(np.percentile(lengths, 99)),
        "test_metrics": metrics,
        "runtime_minutes": (time.time() - start) / 60,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "threads": args.threads,
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"Wrote {OUT_DIR}")
    import shutil

    shutil.rmtree(CKPT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
