# Sentiment Analysis for Customer Feedback: US Airline Tweets

Code, data and results for a three-class sentiment study (negative / neutral / positive) of customer tweets
to six US airlines (Twitter US Airline Sentiment, February 2015). The study compares TF-IDF models (Naive
Bayes, logistic regression, linear SVM, LSA + logistic regression), frozen sentence embeddings with logistic
regression, and a fine-tuned DistilBERT transformer under one evaluation design, and discusses what the
results mean for an airline's customer-care team.

Written for Case Study Part 1 of *Statistics for AI* (PhDAI-730). The accompanying research paper is submitted
separately; every number it reports is produced by this repository and saved in `results/` (mainly
`results/results.json`) or shown in the executed notebook.

## Results at a glance

Test set: 2,894 tweets never used for any choice. Macro-F1 (the mean of the three per-class F1 scores) is the
primary measure; 95% bootstrap confidence intervals in brackets.

| Model | Features | CV macro-F1 (5 folds) | Test macro-F1 [95% CI] | Test accuracy |
|---|---|---|---|---|
| Naive Bayes (complement) | word TF-IDF | 0.738 | 0.737 [0.718, 0.755] | 0.800 |
| Logistic regression | word + char TF-IDF | 0.769 | 0.775 [0.757, 0.791] | 0.817 |
| Linear SVM | word + char TF-IDF | 0.774 | 0.772 [0.754, 0.789] | 0.822 |
| LSA + logistic regression | TF-IDF → 300 SVD components | 0.734 | 0.739 [0.721, 0.758] | 0.806 |
| Logistic regression | all-MiniLM-L6-v2 sentence embeddings | 0.751 | 0.764 [0.745, 0.782] | 0.822 |
| DistilBERT, fine-tuned (CPU) | learned | 0.776 (one validation fold) | **0.797 [0.780, 0.814]** | **0.847** |

DistilBERT beats the linear SVM by 0.025 macro-F1 (paired bootstrap 95% CI [0.009, 0.041]; McNemar p < 0.001).
Neutral tweets are the hardest class for every model. All values: `results/results.json`.

## Quick start (reproduce everything)

Prerequisites: **git** and **Python 3.12** installed (`python3.12` on the PATH; the reported results were
produced with Python 3.12.13), about 3 GB of free disk space (PyTorch and two pretrained models), and internet
access on the first run (to download the packages, the pretrained models and NLTK word lists). No GPU is needed.

**One step:** `setup.sh` creates the environment, installs the pinned packages, runs the tests and re-executes
the notebook (about 30 minutes in total):

```bash
git clone https://github.com/tpattabhi/airline-sentiment-analysis.git
cd airline-sentiment-analysis
bash setup.sh                          # if python3.12 is not on the PATH: PYTHON=/path/to/python3.12 bash setup.sh
```

**Or step by step** (the same commands `setup.sh` runs):

```bash
git clone https://github.com/tpattabhi/airline-sentiment-analysis.git
cd airline-sentiment-analysis

python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # exact versions; requirements-lock.txt pins every dependency

pytest                                 # 18 unit tests (preprocessing, leakage, metrics): ~3 min

# Main analysis: runs every step and rewrites results/ and figures/ (about 25 min on the laptop below)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/sentiment_analysis.ipynb
```

The notebook in the repository is already executed, so all outputs and figures can be read on GitHub without
running anything.

**Optional: retrain DistilBERT.** Everything in this project, including the transformer, was trained on a laptop
CPU; no GPU is used or needed. Fine-tuning DistilBERT is the one slow step (78-96 minutes on the machine below, about 1.5-2 hours on a similar laptop),
so it lives in a separate script and its outputs are saved in `results/distilbert/`; the notebook reads them, so the
notebook runs without it. To reproduce them:

```bash
python scripts/finetune_distilbert.py --quick   # 2-minute smoke test on 600 tweets; writes nothing
python scripts/finetune_distilbert.py --threads 6   # full run as reported; overwrites results/distilbert/
```

then re-run the notebook. The script saves a checkpoint after every epoch in `.cache/distilbert_ckpt/`; if it is
interrupted (sleep, power loss, Ctrl-C), running the same command again resumes from the last completed epoch and
gives the same result as an uninterrupted run (`--restart` starts over). It fixes every random seed and uses
deterministic algorithms, so a rerun on the same hardware, thread count (`--threads 6` was used for the reported
run) and library versions reproduces the saved outputs. Both pretrained models are pinned to the Hugging Face
revisions used (`src/sentiment/config.py`). On a different CPU, floating-point differences may change a handful of
DistilBERT or sentence-embedding predictions (and therefore the third decimal of their metrics). A fresh install of
this repository on the same laptop reproduced every test-set number exactly; nine cross-validation values differed in
the fourth decimal (largest: sentence-embedding CV macro-F1 0.7506 vs 0.7511). Retraining DistilBERT in that fresh
install (`--threads 6`, 78 minutes) gave identical predictions and probabilities for all 2,894 test tweets.

Useful settings: `N_JOBS=2 jupyter nbconvert ...` limits parallel cross-validation fits on machines with little
memory (default: all cores).

## What the analysis does

| Step | Where | Notes |
|---|---|---|
| Data loading and audit | `src/sentiment/data.py`, notebook §2 | SHA-256 check; one row per tweet; every raw row accounted for (14,640 → 14,467); airline column corrected ("Delta" rows are @JetBlue tweets) |
| Train/test split | `data.make_splits` | Stratified 80/20, grouped so identical texts never straddle the split; 5 fixed CV folds inside the training set |
| Preprocessing | `src/sentiment/preprocess.py`, notebook §3 | Tokenization, lower-casing, URL/mention masking, punctuation and stop-word removal, lemmatization, **negation handling** (contractions expanded, negations kept, `NOT_` scope marking); each step tested by cross-validation |
| Feature extraction | `src/sentiment/features.py`, notebook §4 | Word and character TF-IDF; frozen `all-MiniLM-L6-v2` sentence embeddings; LSA (truncated SVD) view of the feature space |
| Model training | `src/sentiment/models.py`, notebook §5 | `GridSearchCV` over the same 5 folds, scored by macro-F1; every learned transformation inside a `Pipeline` (refit per fold) |
| Transformer | `scripts/finetune_distilbert.py` | DistilBERT fine-tuned with AdamW; epochs chosen on a validation fold; refit on the full training set |
| Evaluation | `src/sentiment/evaluate.py`, notebook §6-7 | Accuracy, per-class precision/recall/F1, macro-F1, confusion matrices, ROC curves; bootstrap CIs, paired bootstrap and McNemar tests |
| Interpretation | notebook §8-11 | Training curves, coefficients, negation analysis, error analysis, robustness checks, business analysis |

**Leakage controls.** The test set (2,894 tweets) is used once, after all choices were made on the training set.
TF-IDF vocabularies and IDF weights, SVD components and classifier weights are fitted only on training folds
(`tests/test_pipeline.py::test_no_leakage_vocabulary_fitted_on_training_fold_only` checks this). The tweet-level
cleaning and the pretrained embedding model learn nothing from the data.

## Repository layout

```
data/Tweets.csv                   the dataset (CC BY-NC-SA 4.0; see data/README.md)
src/sentiment/                    library code used by the notebook and the script
    config.py                     paths, seed (2026), label order
    data.py                       loading, checksum, de-duplication, row accounting, splits
    preprocess.py                 normalization, tokenization, stop words, lemmatization, negation marking
    features.py                   TF-IDF builders, sentence-embedding transformer (with cache)
    models.py                     model pipelines and hyperparameter grids
    evaluate.py                   metrics, bootstrap CIs, paired tests
    plots.py                      figure functions
notebooks/sentiment_analysis.ipynb   main analysis (executed; outputs included)
notebooks/sentiment_analysis.py      the same notebook as a plain script (jupytext "percent" format)
scripts/finetune_distilbert.py    DistilBERT fine-tuning (optional rerun)
results/                          results.json (every number in the paper), CSV tables, predictions
results/distilbert/               DistilBERT summary, training history and test predictions
figures/                          PNG figures used in the paper
tests/                            pytest unit tests
requirements.txt                  direct dependencies (pinned); requirements-lock.txt: full environment
setup.sh                          one-step setup and full rerun (venv, install, tests, notebook)
```

`notebooks/sentiment_analysis.py` and the `.ipynb` are kept in sync with
`jupytext --sync notebooks/sentiment_analysis.ipynb`.

## Where each result in the paper comes from

| Paper item | Notebook section | Output |
|---|---|---|
| Tables 1–3, Figure 1 (data, audit, summary statistics) | §2 | `results.json` → `data`, `split`; `figures/fig1_data_overview.png` |
| Table 4 (preprocessing examples) | §3 | `results.json` → `preprocessing_examples` |
| Table 5, Figure 2 (preprocessing comparison) | §3 | `results/preprocessing_ablation.csv`; `figures/fig2_preprocessing_ablation.png` |
| Section 4.3, Figure 3 (feature space) | §4 | `results.json` → `features`; `figures/fig3_feature_space.png` |
| Table 6 (grids, selected settings, CV scores) | §5; DistilBERT script | `results/cv_results.csv`; `results/distilbert/summary.json` |
| Tables 7–8, Figures 4–6 (test results, confusion matrices, ROC) | §6 | `results/test_metrics.csv`, `results/test_per_class.csv`; `figures/fig4`–`fig6` |
| Table 9 (paired tests) | §7 | `results/model_comparisons.csv` |
| Figure 7 (training behavior) | §8 | `results/distilbert/history_*.csv`; `figures/fig7_training_behavior.png` |
| Figure 8 (learning curves), robustness checks | §10 | `results.json` → `robustness`; `figures/fig8_learning_curve.png` |
| Section 7.1, Figure 9 (business analysis) | §11 | `results.json` → `business`; `figures/fig9_business.png` |
| Section 7.2, Figure 10, Appendix B (features, negation, errors) | §9 | `results.json` → `top_features`, `negation`, `errors`; `figures/fig10_top_features.png` |
| Per-tweet test predictions of every model | §12 | `results/test_predictions_all_models.csv`, `results/distilbert/test_predictions.csv` |

## Data and licenses

- Data: *Twitter US Airline Sentiment*, Figure Eight (CrowdFlower), via Kaggle
  (<https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment>), CC BY-NC-SA 4.0; redistributed
  unchanged for non-commercial academic use. Details and the checksum: `data/README.md`.
- Pretrained models (downloaded automatically from the Hugging Face Hub on first use):
  `distilbert-base-uncased` (Apache-2.0) and `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).
- Code: MIT License (`LICENSE`).

## Environment used for the reported results

macOS 15.7 on an Intel Core i5-8257U (4 cores, 8 threads, 1.4 GHz), 8 GB RAM, no GPU, Python 3.12.13, packages as in `requirements-lock.txt`.
PyTorch 2.2.2 is pinned because it is the last version with Intel-Mac builds; it requires NumPy 1.x, which in
turn fixes transformers to the 4.x series.
