"""Project-wide constants for TweetLens. Later modules add their own entries here."""

from pathlib import Path

# Paths (resolved from this file, so they work from any working directory)
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Tweets.csv"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "clean.csv"
NOTES_PATH = ROOT_DIR / "docs" / "report_notes.md"

# Reproducibility (NFR-06)
RANDOM_SEED = 42

# Training dataset columns (Twitter US Airline Sentiment)
TEXT_COLUMN = "text"
LABEL_COLUMN = "airline_sentiment"
CLEAN_TEXT_COLUMN = "clean_text"
HASHTAGS_COLUMN = "hashtags"

# Upload validation (module M04, NFR-15)
MAX_UPLOAD_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Canonical column name -> accepted header names (Section 5.2 of the plan).
# The first alias in each list is the canonical name and has the highest priority.
ACCEPTED_HEADERS = {
    "text": ["text", "tweet", "content", "full_text"],
    "likes": ["likes", "favorite_count", "favorites"],
    "reposts": ["reposts", "retweets", "retweet_count"],
    "created_at": ["created_at", "date", "timestamp", "tweet_created"],
    "tweet_id": ["tweet_id", "id"],
}

# Split and feature extraction (module M05)
MODELS_DIR = ROOT_DIR / "models"
TRAIN_DATA_PATH = ROOT_DIR / "data" / "processed" / "train.csv"
TEST_DATA_PATH = ROOT_DIR / "data" / "processed" / "test.csv"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"

TEST_SIZE = 0.2                 # stratified 80/20 split
SPLIT_TOLERANCE_PP = 1.0        # class share in train/test must be within 1 percentage point (TC10)
CLASS_ORDER = ["negative", "neutral", "positive"]

# TF-IDF settings from Section 13 (Day 2, Hour 1) of the plan.
# token_pattern keeps apostrophes inside words ("don't" stays one token) and keeps
# "!" and "?" as tokens. sklearn's default pattern would split "don't" into "don"
# and drop the "t", which would destroy the negation that preprocessing kept.
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "max_features": 10000,
    "min_df": 2,
    "sublinear_tf": True,
    "token_pattern": r"[a-z0-9]+(?:'[a-z0-9]+)*|[!?]",
}

# Logistic Regression training (module M06)
LOGREG_PATH = MODELS_DIR / "logreg.joblib"
LOGREG_INFO_PATH = MODELS_DIR / "logreg_info.json"        # best C, CV scores, training time
CV_RESULTS_PATH = MODELS_DIR / "cv_results_logreg.csv"    # one row per C value

CV_FOLDS = 5
LOGREG_C_GRID = [0.5, 1, 2, 5]   # small grid from Section 13 of the plan
LOGREG_MAX_ITER = 1000

# Evaluation (module M07)
METRICS_PATH = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_IMAGE = ROOT_DIR / "docs" / "screenshots" / "confusion_matrix_logreg.png"
MISCLASSIFIED_PATH = ROOT_DIR / "data" / "processed" / "misclassified_logreg.csv"

# Targets for the primary model (objective O3, NFR-02). Targets, not guarantees.
TARGET_ACCURACY = 0.75
TARGET_MACRO_F1 = 0.65

ERROR_SAMPLE_SIZE = 20   # misclassified tweets printed for the error analysis

# Comparison models (module M08)
KNN_PATH = MODELS_DIR / "knn.joblib"
TREE_PATH = MODELS_DIR / "decision_tree.joblib"
ANN_PATH = MODELS_DIR / "ann.joblib"
COMPARISON_INFO_PATH = MODELS_DIR / "comparison_info.json"      # settings and training times
COMPARISON_CV_PATH = MODELS_DIR / "cv_results_comparison.csv"   # CV scores for KNN and Decision Tree
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"     # the 4-row table (FR-24)
MODEL_METRICS_PATH = MODELS_DIR / "metrics_all_models.json"     # full metrics of all 4 models
COMPARISON_CHART_IMAGE = ROOT_DIR / "docs" / "screenshots" / "model_comparison.png"

# Display name -> saved file. Day 3 (predict.py) and Day 4 (model selector) use this registry.
MODEL_FILES = {
    "Logistic Regression": LOGREG_PATH,
    "KNN": KNN_PATH,
    "Decision Tree": TREE_PATH,
    "ANN": ANN_PATH,
}
DEFAULT_MODEL = "Logistic Regression"

KNN_K_GRID = [5, 11, 21]          # k values from Section 4.2 of the plan
TREE_DEPTH_GRID = [10, 20, 40]    # small max_depth grid
ANN_HIDDEN_UNITS = 128            # one hidden layer of 128 ReLU units
ANN_MAX_ITER = 200
MACRO_F1_REPORT_MARGIN_PP = 3.0   # plan: if another model beats Logistic Regression by more than 3 points of macro-F1, report it

# Prediction (module M09)
SENTIMENT_COLUMN = "sentiment"          # predicted label added to a table
CONFIDENCE_COLUMN = "confidence"        # highest class probability
PROBABILITY_PREFIX = "prob_"
PROBABILITY_COLUMNS = [PROBABILITY_PREFIX + label for label in CLASS_ORDER]  # prob_negative, prob_neutral, prob_positive
MAX_SINGLE_TEXT_CHARS = 1000            # limit for the Live Predictor text box
SPEED_TEST_ROWS = 1000                  # plan: 1,000 rows in about 3 seconds

# Hashtag analysis (module M10)
HASHTAG_COUNT_COLUMNS = ["hashtag", "count", "tweets"]
DEFAULT_TOP_HASHTAGS = 10      # default value of the Top-N slider
MAX_TOP_HASHTAGS = 50          # upper limit of the Top-N slider
NO_HASHTAGS_MESSAGE = (
    "No hashtags were found in the analyzed tweets, so there is nothing to rank here."
)

# Engagement analysis (module M11)
LIKES_COLUMN = "likes"
REPOSTS_COLUMN = "reposts"
ENGAGEMENT_COLUMN = "engagement"   # likes + reposts of one tweet
ENGAGEMENT_SUMMARY_COLUMNS = ["metric", "total", "mean", "median", "max", "nonzero_tweets"]
DEFAULT_TOP_TWEETS = 10            # default size of the "most engaged tweets" table
MAX_TOP_TWEETS = 50                # upper limit for that table
NO_ENGAGEMENT_MESSAGE = (
    "This file has no likes or reposts columns, so the engagement views are skipped. "
    "Add a likes and/or reposts column (see the About and Help page) to see them."
)

# Trends, sample data and edge files (module M12)
CREATED_AT_COLUMN = "created_at"
TREND_FREQUENCIES = ["day", "week"]
DEFAULT_TREND_FREQUENCY = "day"
TREND_COLUMNS = ["period", *CLASS_ORDER, "total"]   # period, negative, neutral, positive, total

NO_TIMESTAMPS_MESSAGE = (
    "This file has no date column, so the Time Trends page is skipped. "
    "Add a created_at, date or timestamp column (see the About and Help page) to see it."
)
NO_VALID_DATES_MESSAGE = (
    "None of the dates in this file could be read, so the Time Trends page is skipped. "
    "Use a format such as 2026-11-02 14:30:00."
)

# Bundled sample file for demos (FR-02). Likes, reposts and dates are SIMULATED.
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample" / "sample_tweets.csv"
SAMPLE_NOTE_PATH = ROOT_DIR / "data" / "sample" / "SAMPLE_DATA_NOTE.md"
SAMPLE_ROWS = 300
SAMPLE_START_DATE = "2026-11-02"   # a Monday, so the weekly view starts cleanly
SAMPLE_DAYS = 21                   # simulated dates cover three full weeks

# Edge-case CSV files used by the tests (Section 13, Day 3 Hour 4)
EDGE_DATA_DIR = ROOT_DIR / "tests" / "data"


# App skeleton (module M13)
APP_TITLE = "TweetLens"
APP_SUBTITLE = "Twitter Trend Analyzer"
STREAMLIT_CONFIG_PATH = ROOT_DIR / ".streamlit" / "config.toml"



# Sentiment dashboard (module M15)
DASHBOARD_TABLE_ROWS = 500                # most rows drawn in the tweet table
DEFAULT_CONFIDENCE_RANGE = (0.0, 1.0)     # slider start values
CONFIDENCE_STEP = 0.01
HISTOGRAM_BIN_SIZE = 0.05                 # bins of 5 percentage points
LOW_CONFIDENCE_LIMIT = 0.5                # below this the label is "less certain"
TABLE_SORT_OPTIONS = ["Original order", "Confidence, high to low", "Confidence, low to high"]
NO_MATCH_MESSAGE = (
    "No tweets match the current filters. Widen the confidence range, select more "
    "sentiments or clear the keyword."
)


# Hashtags and Engagement pages (module M16)
NO_HASHTAG_MATCH_MESSAGE = "No hashtag matches this search. Clear the search box to see all hashtags."
NO_TOP_TWEETS_MESSAGE = "No tweet has a value above 0 for this metric, so there is nothing to rank."
METRIC_LABELS = {"likes": "Likes", "reposts": "Reposts", "engagement": "Likes + reposts"}



# Time Trends, Live Predictor and Model Performance pages (module M17)
TREND_FREQUENCY_LABELS = {"day": "Day", "week": "Week"}   # keys equal TREND_FREQUENCIES

# (key, button label, text) of the one-click examples on the Live Predictor page
LIVE_EXAMPLES = [
    ("positive", "Positive example", "Thank you so much, great flight and a wonderful crew!"),
    ("negative", "Negative example", "Worst airline ever. My bag is lost and the flight was delayed again!!"),
    ("neutral", "Neutral example", "What time does the flight to Dallas leave tomorrow?"),
]
LIVE_EMPTY_MESSAGE = "Please type a tweet first, or press one of the example buttons."
DOMAIN_NOTE = (
    "The model was trained on airline tweets, so tweets about other topics (politics, sports, "
    "products) can be classified less reliably. Neutral tweets and sarcasm are the hardest cases."
)
NO_METRICS_MESSAGE = (
    "The model metrics were not found. Run `python -m src.train` once in the project folder, "
    "then reload this page."
)


# Export, template and About page (module M18)
RESULTS_FILE_SUFFIX = "_tweetlens_results.csv"
TEMPLATE_FILE_NAME = "tweetlens_template.csv"
EXPORT_HELPER_COLUMNS = [CLEAN_TEXT_COLUMN, HASHTAGS_COLUMN]   # internal columns left out of the download

# Replace the placeholder after you push the project (Day 1 Hour 1, Step 7)
REPO_URL = "https://github.com/sana7au/TweetLens-Python-ML"
LIVE_URL = "https://tweetlens-python-ml.streamlit.app"   # optional Streamlit Community Cloud link (Day 7 Hour 1)

PROJECT_INFO = {
    "University": "Air University, Aerospace and Aviation Campus, Kamra",
    "Department": "Computer Science",
    "Course": "Artificial Intelligence",
    "Class": "BSCS-F24B (VB)",
    "Instructor": "Mr. Mustajab Hussain, Lecturer, Department of CS",
}
PROJECT_TEAM = [("Uzbar Azeem", "245381"), ("Sana Fatima", "245207")]


# Test suite (module M19)
TESTCASE_TABLE_CSV = ROOT_DIR / "docs" / "test_case_table.csv"
MANUAL_RESULTS_PATH = ROOT_DIR / "docs" / "manual_test_results.json"   # result of the manual case TC24
TC22_ROWS = 5000                 # TC22: rows in the performance test
TC22_LIMIT_SECONDS = 10.0        # NFR-01
TEST_CELL_MAX_CHARS = 170        # longest text in one cell of the report table