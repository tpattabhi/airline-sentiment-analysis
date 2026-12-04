"""Figure helpers (matplotlib). Every figure in the paper is drawn by one function here and saved to
``figures/`` by the notebook.

Colors: sentiment is a polarity, so the classes use a diverging set (orange = negative, gray = neutral,
blue = positive). Models use a fixed categorical order, and every model is also named on an axis or label,
so no reading depends on color alone.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import LABELS

CLASS_COLORS = {"negative": "#e76624", "neutral": "#8c8c8c", "positive": "#257de0"}
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODEL_ORDER = [
    "Naive Bayes",
    "Logistic regression",
    "Linear SVM",
    "LSA + logistic regression",
    "Sentence embeddings + logistic regression",
    "DistilBERT (fine-tuned)",
]


def model_color(name: str) -> str:
    """Each model keeps one color in every figure (color follows the entity, not its position)."""
    return MODEL_COLORS[MODEL_ORDER.index(name) % len(MODEL_COLORS)] if name in MODEL_ORDER else MUTED


TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def panel_label(ax, letter):
    """Prefix the panel's title with its letter, left-aligned (call after setting the title)."""
    title = ax.get_title()
    ax.set_title("")
    ax.set_title(f"{letter}   {title}" if title else letter, loc="left", fontweight="bold")


def data_overview(df: pd.DataFrame):
    """A: sentiment counts; B: sentiment mix by airline; C: negative reasons; D: annotator confidence."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    counts = df.airline_sentiment.value_counts().reindex(LABELS)
    bars = ax.bar(LABELS, counts, color=[CLASS_COLORS[c] for c in LABELS], width=0.6)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=9)
    ax.set(title="Tweets by sentiment label", ylabel="Tweets", ylim=(0, counts.max() * 1.18))
    panel_label(ax, "A")

    ax = axes[0, 1]
    mix = pd.crosstab(df.airline, df.airline_sentiment, normalize="index").reindex(columns=LABELS)
    mix = mix.sort_values("negative")
    n = df.airline.value_counts()
    left = np.zeros(len(mix))
    for lab in LABELS:
        ax.barh(
            [f"{a} (n={n[a]:,})" for a in mix.index],
            mix[lab],
            left=left,
            color=CLASS_COLORS[lab],
            label=lab,
            height=0.65,
            edgecolor="white",
            linewidth=1.5,
        )
        left += mix[lab].to_numpy()
    for i, v in enumerate(mix["negative"]):
        ax.text(0.01, i, f"{v:.0%}", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.set(title="Sentiment mix by airline", xlabel="Share of the airline's tweets", xlim=(0, 1))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28), fontsize=9)
    panel_label(ax, "B")

    ax = axes[1, 0]
    reasons = df.negativereason.value_counts().sort_values()
    ax.barh(reasons.index, reasons, color=CLASS_COLORS["negative"], height=0.65)
    for i, v in enumerate(reasons):
        ax.text(v + 20, i, f"{v:,}", va="center", fontsize=8.5)
    ax.set(title="Reasons given for negative tweets", xlabel="Negative tweets", xlim=(0, reasons.max() * 1.15))
    ax.grid(axis="y", visible=False)
    panel_label(ax, "C")

    ax = axes[1, 1]
    bins = np.linspace(0.3, 1.0, 15)
    for lab in LABELS:
        ax.hist(
            df.loc[df.airline_sentiment == lab, "airline_sentiment_confidence"],
            bins=bins,
            histtype="step",
            linewidth=2,
            color=CLASS_COLORS[lab],
            label=lab,
        )
    ax.set(
        title="Annotator confidence in the label",
        xlabel="Confidence (share of weighted annotator agreement)",
        ylabel="Tweets",
        yscale="log",
    )
    ax.legend(loc="upper left", fontsize=9)
    panel_label(ax, "D")
    fig.tight_layout(h_pad=2.5, w_pad=2)
    return fig


def ablation(table: pd.DataFrame):
    """CV macro-F1 (mean and fold values) for each preprocessing variant; ``table`` has columns
    variant, mean, std, fold scores in ``folds`` (list) and ``chosen`` (bool)."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(t) + 1.2))
    y = np.arange(len(t))
    for i, (_, r) in enumerate(t.iterrows()):
        color = "#257de0" if r.chosen else MUTED
        ax.scatter(r.folds, [i] * len(r.folds), s=14, color=color, alpha=0.45, zorder=2)
        ax.errorbar(r["mean"], i, xerr=r["std"], fmt="o", ms=8, color=color, capsize=3, zorder=3)
        ax.text(r["mean"], i + 0.28, f"{r['mean']:.3f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, t.variant)
    ax.set(
        xlabel="Cross-validated macro-F1 (5 folds; dot = fold, marker = mean ± 1 SD)",
        title="Preprocessing variants (word TF-IDF + logistic regression)",
    )
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def feature_space(svd_xy, svd_y, cum_var, emb_xy, emb_y, n_features: int, density: float):
    """A: training tweets on the first two LSA components; B: cumulative variance captured by SVD
    components; C: training tweets on the first two principal components of the sentence embeddings."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, xy, yy, title, letter in (
        (axes[0], svd_xy, svd_y, "Word TF-IDF: first two LSA components", "A"),
        (axes[2], emb_xy, emb_y, "Sentence embeddings: first two PCs", "C"),
    ):
        for lab in ["neutral", "negative", "positive"]:
            m = np.asarray(yy) == lab
            ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.35, color=CLASS_COLORS[lab], label=lab, rasterized=True)
        ax.set(title=title, xlabel="Component 1", ylabel="Component 2")
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(lab) for lab in ["negative", "neutral", "positive"]]
        ax.legend([handles[i] for i in order], [labels[i] for i in order], markerscale=4, fontsize=9, loc="best")
        panel_label(ax, letter)
    ax = axes[1]
    k = np.arange(1, len(cum_var) + 1)
    ax.plot(k, cum_var, color="#257de0", linewidth=2)
    for kk in (100, 300):
        if kk <= len(cum_var):
            ax.scatter([kk], [cum_var[kk - 1]], color="#257de0", s=36, zorder=3)
            ax.annotate(
                f"{kk} comps: {cum_var[kk - 1]:.0%}",
                (kk, cum_var[kk - 1]),
                textcoords="offset points",
                xytext=(8, -14),
                fontsize=9,
            )
    ax.set(
        title=f"Variance captured (of {n_features:,} features)",
        xlabel="Number of SVD components",
        ylabel="Cumulative share of variance",
        ylim=(0, max(cum_var) * 1.15),
    )
    ax.text(0.98, 0.04, f"matrix density {density:.2%}", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    panel_label(ax, "B")
    fig.tight_layout(w_pad=2.5)
    return fig


def model_comparison(cv: pd.DataFrame, test: pd.DataFrame):
    """A: CV macro-F1 per model (fold dots, mean ± SD); B: test macro-F1 with 95% bootstrap CIs.
    ``cv`` columns: model, folds (list), mean, std. ``test`` columns: model, f1, lo, hi."""
    models = list(test.model)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(models) + 1.6), sharey=True)
    y = np.arange(len(models))[::-1]
    ax = axes[0]
    for yi, name in zip(y, models):
        r = cv.set_index("model").loc[name] if name in set(cv.model) else None
        color = model_color(name)
        if r is None:
            ax.text(
                0.5,
                yi,
                "(no CV: validation fold only)",
                va="center",
                fontsize=8.5,
                color=MUTED,
                transform=ax.get_yaxis_transform(),
            )
            continue
        ax.scatter(r.folds, [yi] * len(r.folds), s=16, color=color, alpha=0.5)
        ax.errorbar(r["mean"], yi, xerr=r["std"], fmt="o", ms=8, color=color, capsize=3)
        ax.text(r["mean"], yi + 0.3, f"{r['mean']:.3f}", ha="center", fontsize=8.5)
    ax.set_yticks(y, models)
    ax.set(title="Cross-validation (training set)", xlabel="Macro-F1")
    ax.grid(axis="y", visible=False)
    panel_label(ax, "A")
    ax = axes[1]
    for yi, (_, r) in zip(y, test.iterrows()):
        color = model_color(r.model)
        ax.errorbar(r.f1, yi, xerr=[[r.f1 - r.lo], [r.hi - r.f1]], fmt="o", ms=8, color=color, capsize=3)
        ax.text(r.f1, yi + 0.3, f"{r.f1:.3f} [{r.lo:.3f}, {r.hi:.3f}]", ha="center", fontsize=8.5)
    ax.set(title="Held-out test set (95% bootstrap CI)", xlabel="Macro-F1", ylim=(-0.6, len(models) - 0.25))
    ax.grid(axis="y", visible=False)
    panel_label(ax, "B")
    lo = min(cv["mean"].min() - 3 * cv["std"].max(), test.lo.min()) - 0.01
    hi = max(cv["mean"].max() + 3 * cv["std"].max(), test.hi.max()) + 0.015
    for ax in axes:
        ax.set_xlim(lo, hi)
    fig.tight_layout(w_pad=2)
    return fig


def confusion_matrices(mats: dict):
    """Row-normalized confusion matrices (cell text: row % and count) for each model in ``mats``."""
    n = len(mats)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, mats.items()):
        share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{share[i, j]:.0%}\n({m[i, j]:,})",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="white" if share[i, j] > 0.55 else TEXT,
                )
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set(xlabel="Predicted", ylabel="True", title=name)
        ax.grid(False)
    fig.tight_layout(w_pad=2)
    return fig


def roc_pr(curves: dict, pr_points: dict):
    """A–C: one-vs-rest ROC curves per class; ``curves`` = {model: one_vs_rest_curves(...)}.
    ``pr_points`` is unused by the drawing but kept for symmetry with the notebook's table."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    names = list(curves)
    for ax, lab, letter in zip(axes, LABELS, "ABC"):
        for k, name in enumerate(names):
            c = curves[name][lab]
            ax.plot(c["fpr"], c["tpr"], linewidth=2, color=model_color(name), label=f"{name} (AUC {c['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1)
        ax.set(title=f"{lab} vs the rest", xlabel="False positive rate")
        ax.legend(fontsize=8, loc="lower right")
        panel_label(ax, letter)
    axes[0].set_ylabel("True positive rate (recall)")
    fig.tight_layout(w_pad=2)
    return fig


def training_curves(steps: pd.DataFrame, epochs: pd.DataFrame, lr_gap: pd.DataFrame):
    """A: DistilBERT mini-batch training loss (phase 1) with per-epoch train/validation loss;
    B: validation macro-F1 per epoch; C: logistic regression train vs validation macro-F1 across C."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axes[0]
    s = steps[steps.phase == "select"]
    ax.plot(s.epoch, s.train_loss, color="#9fc4ef", linewidth=1, label="mini-batch loss (every 20 steps)")
    ax.plot(
        s.epoch, s.train_loss.rolling(10, min_periods=1).mean(), color="#257de0", linewidth=2, label="moving average"
    )
    e = epochs[epochs.phase == "select"]
    ax.plot(e.epoch, e.val_loss, "o-", color="#f47230", linewidth=2, ms=7, label="validation loss (end of epoch)")
    ax.set(title="DistilBERT: loss during fine-tuning", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.legend(fontsize=8.5)
    panel_label(ax, "A")
    ax = axes[1]
    ax.plot(e.epoch, e.val_macro_f1, "o-", color="#257de0", linewidth=2, ms=7)
    best = e.loc[e.val_macro_f1.idxmax()]
    ax.annotate(
        f"chosen: epoch {int(best.epoch)}\n{best.val_macro_f1:.3f}",
        (best.epoch, best.val_macro_f1),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        va="bottom",
        fontsize=9,
    )
    lo_, hi_ = e.val_macro_f1.min(), e.val_macro_f1.max()
    ax.set_ylim(lo_ - 0.1 * (hi_ - lo_), hi_ + 0.45 * (hi_ - lo_))  # headroom for the label
    ax.set(title="DistilBERT: validation macro-F1", xlabel="Epoch", ylabel="Macro-F1 (validation fold)", xticks=e.epoch)
    panel_label(ax, "B")
    ax = axes[2]
    ax.plot(lr_gap.C, lr_gap.train, "o-", color="#f47230", linewidth=2, label="training folds")
    ax.plot(lr_gap.C, lr_gap.val, "o-", color="#257de0", linewidth=2, label="validation folds")
    ax.set(
        xscale="log",
        title="Logistic regression: fit vs penalty",
        xlabel="C (inverse L2 penalty; log scale)",
        ylabel="Macro-F1",
    )
    ax.legend(fontsize=9)
    panel_label(ax, "C")
    fig.tight_layout(w_pad=2)
    return fig


def learning_curve(lc: pd.DataFrame):
    """CV macro-F1 against number of training tweets; ``lc`` columns: model, n, mean, std."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for k, (name, g) in enumerate(lc.groupby("model", sort=False)):
        c = model_color(name)
        ax.plot(g.n, g["mean"], "o-", color=c, linewidth=2, label=name)
        ax.fill_between(g.n, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.15, linewidth=0)
    ax.set(
        xscale="log",
        xlabel="Training tweets (log scale)",
        ylabel="Validation macro-F1 (mean ± 1 SD)",
        title="Learning curves (5-fold CV on the training set)",
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def business(shares: pd.DataFrame, reasons: pd.DataFrame, pr: dict):
    """A: true vs predicted negative share by airline (test set); B: negative reasons by airline (row %);
    C: precision and recall of a "negative" alert queue as the probability threshold changes."""
    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1])
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(shares))
    ax.barh(y + 0.18, shares.true_share, height=0.34, color=CLASS_COLORS["negative"], label="labeled")
    ax.barh(y - 0.18, shares.pred_share, height=0.34, color="#f7b48f", label="predicted")
    ax.set_yticks(y, shares.airline)
    for yi, (t, p) in enumerate(zip(shares.true_share, shares.pred_share)):
        ax.text(max(t, p) + 0.01, yi, f"{t:.0%} / {p:.0%}", va="center", fontsize=8.5)
    ax.set(title="Negative share by airline (test set)", xlabel="Share of tweets", xlim=(0, 1.05))
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    panel_label(ax, "A")
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(reasons.to_numpy(), cmap="Oranges", aspect="auto", vmin=0)
    ax.set_xticks(range(reasons.shape[1]), reasons.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(reasons.shape[0]), reasons.index)
    for i in range(reasons.shape[0]):
        for j in range(reasons.shape[1]):
            v = reasons.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v > reasons.to_numpy().max() * 0.6 else TEXT,
            )
    ax.set_title("Negative reasons (% of each airline's negatives)")
    ax.grid(False)
    panel_label(ax, "B")
    ax = fig.add_subplot(gs[2])
    ax.plot(pr["threshold"], pr["precision"], color="#257de0", linewidth=2, label="precision")
    ax.plot(pr["threshold"], pr["recall"], color="#f47230", linewidth=2, label="recall")
    ax.set(title='"Negative" alert queue', xlabel="Probability threshold for flagging a tweet", ylim=(0, 1.02))
    ax.legend(fontsize=9, loc="lower left")
    panel_label(ax, "C")
    fig.tight_layout(w_pad=2)
    return fig


def top_features(coefs: dict, k: int = 12):
    """Largest logistic-regression coefficients per class; ``coefs`` = {class: Series(feature → coef)}."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, lab, letter in zip(axes, LABELS, "ABC"):
        s = coefs[lab].sort_values().tail(k)
        ax.barh(s.index, s.values, color=CLASS_COLORS[lab], height=0.65)
        ax.set(title=f"Strongest evidence for {lab}", xlabel="Coefficient (log-odds per unit TF-IDF)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=9)
        panel_label(ax, letter)
    fig.tight_layout(w_pad=2)
    return fig
