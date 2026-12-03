"""Project-wide constants: paths, the random seed and the label order.

Every script and the notebook import these, so a single change here (for example the seed) applies
everywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "Tweets.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CACHE_DIR = ROOT / ".cache"            # embeddings and NLTK data (re-created if deleted; not in git)
NLTK_DIR = CACHE_DIR / "nltk_data"

# SHA-256 of data/Tweets.csv as downloaded from Kaggle (crowdflower/twitter-airline-sentiment, version 4).
DATA_SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"

SEED = 2026
TEST_SIZE = 0.20          # share of tweets held out as the final test set
N_FOLDS = 5               # cross-validation folds inside the training set

LABELS = ["negative", "neutral", "positive"]   # fixed order used in every table and confusion matrix
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRANSFORMER_MODEL = "distilbert-base-uncased"
# Hugging Face Hub commits used for the reported results (pinned so a rerun downloads the same weights).
SENTENCE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TRANSFORMER_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
