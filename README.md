# TweetLens: Twitter Trend Analyzer

**TweetLens** turns a raw collection of tweets into a readable summary of public discussion. A user uploads a CSV file of tweets, and the application validates and cleans it, classifies every tweet as **positive, negative or neutral**, ranks the most frequent **hashtags**, summarizes **likes and reposts**, and shows everything in an interactive dashboard. Thousands of short, noisy posts can be understood without reading them one by one.

Semester project for **Artificial Intelligence**, Department of Computer Science, Air University, Aerospace and Aviation Campus, Kamra (BSCS-5B, Fall 2026).

| | |
|---|---|
| **Live demo** | https://tweetlens-python-ml.streamlit.app |
| **Source code** | https://github.com/sana7au/TweetLens-Python-ML |

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Algorithm Used](#2-algorithm-used)
3. [Key Results](#3-key-results)
4. [Project Structure](#4-project-structure)
5. [Setup Commands](#5-setup-commands)
6. [Usage Instructions](#6-usage-instructions)
7. [Upload CSV Format](#7-upload-csv-format)
8. [Example Inputs and Outputs](#8-example-inputs-and-outputs)
9. [Dataset and Sample Data](#9-dataset-and-sample-data)
10. [Models](#10-models)
11. [Testing](#11-testing)
12. [Limitations](#12-limitations)
13. [Documentation and Demo Links](#13-documentation-and-demo-links)

---

## 1. Project Overview

### Problem
Social platforms produce huge volumes of short, informal text. Reading thousands of tweets by hand is slow and inconsistent, and slang, links, duplicates and missing values make the text hard to analyze. A consistent, automatic view of sentiment, popular hashtags and audience reaction is therefore valuable.

### Solution
TweetLens answers three questions from one CSV file, without needing access to the live Twitter/X platform:

1. How do people feel? (sentiment label and confidence for every tweet)
2. What are they talking about? (most frequent hashtags)
3. Which posts attract the most reaction? (likes and reposts summaries)

### Features

- Upload validation with friendly error messages (size, empty file, encoding, missing text column)
- Automatic header matching, so common exports work without renaming columns
- Text cleaning that keeps negations, followed by sentiment classification with a confidence score
- Interactive sentiment dashboard with filters (sentiment, confidence range, keyword) and filtered CSV download
- Top-N hashtag ranking with the sentiment split inside each hashtag
- Likes and reposts summaries overall and by sentiment, plus the most engaged tweets
- Optional sentiment-over-time view (per day or per week) when valid dates are present
- Live Predictor for single tweets, with class probabilities
- Model Performance page with metrics, confusion matrix and the four-model comparison
- Nine-page Streamlit web app that runs fully offline on a CPU

### Scope

| | |
|---|---|
| **In scope** | English tweets supplied as CSV, three-class sentiment, hashtag frequency, engagement summary, optional time trend, local web dashboard |
| **Out of scope** | Live Twitter/X integration, multilingual analysis, image analysis, advanced sarcasm detection, platform-wide trend claims |
| **Constraints** | Only permitted algorithms, no ready-made AI service, CPU only, free tools only, upload limit of 20 MB (about 50,000 tweets) |

---

## 2. Algorithm Used

**Primary algorithm: Logistic Regression** (multinomial, L2 regularization, balanced class weights), trained from scratch on **TF-IDF** features (unigrams and bigrams, 10,000 terms) using scikit-learn. No pretrained sentiment tool, external API or unlisted algorithm is used.

**Comparison models** (trained on the same split and features to justify the choice): K-Nearest Neighbors, Decision Tree and Artificial Neural Network (MLP). All four algorithms are from the permitted list by instructor (Linear Regression, Logistic Regression, KNN, Decision Tree, ANN).

### How it works

1. Each cleaned tweet becomes a vector of TF-IDF weights. Words that are frequent in a tweet but rare across all tweets receive higher weights.
2. For each of the three classes the model keeps one weight per feature plus a bias. The class score is the weighted sum of the tweet's feature values.
3. The softmax function turns the three scores into three probabilities that add up to 1. The class with the highest probability is the predicted label, and that probability is shown as the **confidence score**.
4. Training minimizes cross-entropy loss with L2 regularization. Balanced class weights compensate for negative tweets making up about 63% of the data.

### Key design choices

- Stratified 80/20 train/test split with seed 42. The test split is used once, for the final evaluation.
- Hyperparameters are tuned with stratified 5-fold cross-validation on the training split only, scored by macro-F1.
- TF-IDF is fitted on training data only, and is refitted inside each cross-validation fold, so there is no data leakage.
- Negation words (not, no, never, n't) are kept, and no stop-word list is applied.
- The token pattern keeps apostrophes inside words, so "don't" stays one token.
- One saved vectorizer and the saved models are reused for every uploaded file, so training tweets and uploaded tweets receive identical treatment.

### Workflow

```
OFFLINE TRAINING (run once)                  ONLINE ANALYSIS (every upload)
---------------------------                  ------------------------------
Load labeled dataset                         Upload CSV or load sample file
  -> Clean text (drop blanks/duplicates,       -> Format valid?  --no--> friendly error message
     remove URLs/mentions, keep negations)     -> Clean text (same cleaning function)
  -> Stratified 80/20 split (seed 42)          -> Transform with the saved vectorizer
  -> Fit TF-IDF on training set ONLY           -> Predict sentiment + confidence
  -> Cross-validate (5-fold) and train         -> Extract hashtags, summarize engagement
     Logistic Regression, KNN, Tree, ANN       -> Valid timestamps? -> build time trend / skip
  -> Evaluate once on unseen test set          -> Dashboard: charts, filters, tables
  -> Targets met? --no--> tune parameters      -> Download results CSV
  -> Save vectorizer and models
```

---

## 3. Key Results

All models were evaluated once on the same unseen test set of 2,886 tweets.

| Model | Accuracy | Macro-F1 | Training time | Prediction time |
|---|---|---|---|---|
| **Logistic Regression (primary)** | 0.7911 | **0.7479** | 1.18 s | 0.004 s |
| KNN (k = 11, cosine) | 0.7464 | 0.6621 | 0.08 s | 1.77 s |
| Decision Tree (max_depth 40, balanced) | 0.6386 | 0.5988 | 5.10 s | 0.004 s |
| ANN (128 ReLU units, early stopping) | 0.8046 | 0.7471 | 97.65 s | 0.08 s |

- Logistic Regression exceeds the targets of 75% accuracy and 0.65 macro-F1.
- It matches the ANN on macro-F1 while training about 80 times faster.
- A 5,000-tweet upload is analyzed in 0.69 seconds.
- Per-class F1 on the test set: negative 0.8611, neutral 0.6443, positive 0.7382.

Full tables, the confusion matrix, error analysis and test cases are in the final report.

---

## 4. Project Structure

```
TweetLens-Python-ML/
├── app.py                      # Streamlit entry point and Home page
├── pages/                      # Streamlit pages
│   ├── 1_Upload_and_Analyze.py
│   ├── 2_Sentiment_Dashboard.py
│   ├── 3_Hashtags.py
│   ├── 4_Engagement.py
│   ├── 5_Time_Trends.py
│   ├── 6_Live_Predictor.py
│   ├── 7_Model_Performance.py
│   └── 8_About_and_Help.py
├── src/                        # All business logic (testable without the UI)
│   ├── config.py               # Constants, paths, parameters, messages
│   ├── preprocess.py           # Text cleaning pipeline
│   ├── validators.py           # Upload validation, header aliases, encoding fallback
│   ├── features.py             # Stratified split and TF-IDF
│   ├── train.py                # Cross-validation and training of the four models
│   ├── evaluate.py             # Metrics, confusion matrix, error analysis, comparison
│   ├── predict.py              # Batch and single-text prediction with confidence
│   ├── hashtags.py             # Hashtag extraction, counting and ranking
│   ├── engagement.py           # Likes and reposts summaries
│   ├── trends.py               # Sentiment over time and sample data builder
│   ├── dashboard.py            # Filters, KPI values, percentages
│   ├── export.py               # Results CSV and template CSV
│   ├── theme.py                # Colors and page list shared by all pages
│   └── testcases.py            # Documented test cases run as code
├── models/                     # Saved vectorizer, trained model(s) and metric files
├── data/
│   ├── raw/                    # Training dataset goes here (Tweets.csv)
│   ├── processed/              # Generated by the pipeline
│   └── sample/                 # Demo file: sample_tweets.csv (300 tweets)
├── tests/                      # Automated pytest suite and edge-case CSV files
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis
├── docs/                       # Test tables, screenshots
│   └── screenshots/
├── .streamlit/config.toml      # Theme and 20 MB upload cap
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 5. Setup Commands

**Requirements:** Python 3.12, a CPU (no GPU needed). The project was developed and tested on Windows 11.

### 5.1 Create the environment and install dependencies

**Windows (PowerShell or Command Prompt)**

```bash
git clone https://github.com/sana7au/TweetLens-Python-ML.git
cd TweetLens-Python-ML
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS**

```bash
git clone https://github.com/sana7au/TweetLens-Python-ML.git
cd TweetLens-Python-ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5.2 Run the application (quickest path)

The trained vectorizer and the Logistic Regression model are included in `models/`, and the sample file is included in `data/sample/`, so the app runs immediately:

```bash
streamlit run app.py
```

Streamlit prints a local address (normally `http://localhost:8501`). Open it in a browser.

### 5.3 Reproduce all results from a clean clone

To rebuild the processed data, features, models and metrics from the training dataset, place the labeled training file `Tweets.csv` (Twitter US Airline Sentiment, Crowdflower) in `data/raw/`, then run the following commands in order:

```bash
python -m src.preprocess     # clean the dataset
python -m src.features       # stratified split and TF-IDF vectorizer
python -m src.train          # cross-validate and train four models
python -m src.evaluate       # evaluate on the unseen test set, write metrics and charts
python -m pytest -q          # run the automated tests
streamlit run app.py         # start the application
```

Optional rebuild of the demo file: `python -m src.trends`

All random choices use seed **42**, so the reported numbers are reproducible.

---

## 6. Usage Instructions

1. Start the app with `streamlit run app.py`.
2. **Upload and Analyze:** choose the classification model, then either upload your own CSV file or click **Use sample data** to load the bundled 300-tweet sample. The page shows data-quality cards (rows in, rows removed by reason, rows analyzed) and a preview of the predictions.
3. **Sentiment Dashboard:** view the sentiment distribution, confidence histogram and tweet table. Use the sidebar filters (sentiment, confidence range, keyword) and download the filtered tweets as CSV.
4. **Hashtags:** see the top-N hashtags and the sentiment inside each one. Use the slider and search box.
5. **Engagement:** see likes and reposts summaries, averages by sentiment and the most engaged tweets.
6. **Time Trends:** see sentiment counts per day or per week (needs a date column).
7. **Live Predictor:** type or paste a single tweet, or press an example button, to see the label, confidence and probability of each class.
8. **Model Performance:** inspect accuracy, precision, recall, F1, the confusion matrix and the four-model comparison.
9. **About and Help:** read the CSV format guide and limitations, and download a template CSV.

### Pages at a glance

| Page | Content | Interactive elements |
|---|---|---|
| Home | Introduction and 3-step guide | Quick-start buttons |
| Upload and Analyze | Uploader, validation, data-quality cards, preview | Model selector, spinner, error messages |
| Sentiment Dashboard | KPI cards, donut chart, confidence histogram, tweet table | Sidebar filters, filtered CSV download |
| Hashtags | Top-N bar chart, stacked sentiment bars, ranking table | Top-N slider, hashtag search |
| Engagement | KPI cards, average by sentiment, top engaged tweets | Metric selector (likes, reposts, both) |
| Time Trends | Sentiment counts per day or week | Day/week toggle |
| Live Predictor | Label, confidence and probability bars | Example buttons, model selector |
| Model Performance | Metrics, confusion matrix, four-model comparison | Model dropdown |
| About and Help | CSV guide, limitations | Template CSV download |

### Downloading results
The results file contains the original columns followed by `sentiment`, `confidence`, `prob_negative`, `prob_neutral` and `prob_positive`. It is written as UTF-8 with a byte order mark so Excel shows emojis correctly, and text cells beginning with `=`, `+` or `-` receive a leading apostrophe to prevent CSV formula injection.

---

## 7. Upload CSV Format

Upload a comma-separated file with a header row, up to **20 MB**. Only the `text` column is required. Header names are matched case-insensitively against the accepted names below, and any additional columns are kept.

| Column | Required | Accepted header names | Rule |
|---|---|---|---|
| `text` | Yes | text, tweet, content, full_text | Non-empty string; blank rows are dropped and counted |
| `likes` | No | likes, favorite_count, favorites | Whole number; invalid values become 0 |
| `reposts` | No | reposts, retweets, retweet_count | Whole number; invalid values become 0 |
| `created_at` | No | created_at, date, timestamp, tweet_created | Parsable date; invalid dates are ignored by the Time Trends page only |
| `tweet_id` | No | tweet_id, id | Used only for display |

Minimal valid file:

```csv
tweet_id,text,likes,reposts,created_at
1,"Thank you so much, great flight and a wonderful crew!",12,3,2026-11-02 09:15:00
2,"Worst airline ever. My bag is lost and the flight was delayed again!!",1,0,2026-11-02 11:40:00
3,"What time does the flight to Dallas leave tomorrow?",0,0,2026-11-03 08:05:00
```

### Input validation and error handling

| Situation | Behavior |
|---|---|
| File larger than 20 MB | Rejected with a readable message |
| Empty file | "The file is empty. Please upload a CSV that contains tweets." |
| Wrong encoding | UTF-8 is tried first, then latin-1, so Excel exports load without a crash |
| No text column | Message listing the accepted names and the columns found in the file |
| Alternative header names | Mapped automatically (for example `tweet` to `text`, `retweets` to `reposts`) |
| Invalid likes or reposts | Converted to 0 and counted in the data-quality summary |
| Invalid dates | Ignored by the Time Trends page only, and counted in a note |
| Blank text or duplicates | Removed during preprocessing and reported in the data-quality cards |
| No hashtags, engagement or dates | Information message instead of an error |

Unexpected errors are shown as readable messages, and no traceback is displayed to the user. Uploaded files are processed in memory and are not stored.

---

## 8. Example Inputs and Outputs

### 8.1 Text cleaning (before and after)

| Before | After |
|---|---|
| `@SouthwestAir you guys are so clever 😍 http://t.co/...` | `you guys are so clever` |
| `@united 2nd time in a row I've been over charged by 100's of $$ on my plane ticket WHY? #united` | `2nd time in a row i've been over charged by 100's of on my plane ticket why? united` |
| `@SouthwestAir Just DMed you my confirmation number.` | `just dmed you my confirmation number` |

### 8.2 Single-tweet predictions (Live Predictor, Logistic Regression)

| Input tweet | Sentiment | Confidence |
|---|---|---|
| Thank you so much, great flight and a wonderful crew! | Positive | 1.00 |
| Worst airline ever. My bag is lost and the flight was delayed again!! | Negative | 0.97 |
| What time does the flight to Dallas leave tomorrow? | Neutral | 0.87 |
| not happy with the service | Negative | 0.62 |

### 8.3 Rows from the bundled sample file

| Tweet text (input) | Sentiment | Confidence |
|---|---|---|
| @AmericanAir @cnnbrk she tried they are not doing anything said they would talk to stewardess about serving drunks drinks how does that help | Negative | 0.78 |
| @AmericanAir first my sister had ZERO food in her cross country flight with no type of warning or voucher | Negative | 0.57 |
| @Usairways thanks for making miss connection, getting rebooked, missing that too, and a miserable day. Started my day @ 4:30am for nothing! | Negative | 0.67 |
| @united, more lies... http://t.co/BEqoTLNugc | Neutral | 0.43 |

### 8.4 Summary output for the sample file (300 tweets)

| Output | Value |
|---|---|
| Predicted sentiment | 169 negative (56.3%), 83 neutral (27.7%), 48 positive (16.0%) |
| Mean confidence | 0.712 (12.7% of tweets below 0.5) |
| Pipeline time | 0.38 s |
| Top hashtags | #destinationdragons (3), #badservice (2), #customerservice (2) |
| Likes (simulated) | total 653, mean 2.18, median 1, maximum 15 |
| Reposts (simulated) | total 196, mean 0.65, median 0, maximum 6 |

### 8.5 Error-handling example

Uploading a CSV that has no text column (columns `tweet_id`, `comment`, `likes`) produces:

> No text column found. The file needs a column named one of: text, tweet, content, full_text. Columns found in your file: tweet_id, comment, likes.

### 8.6 Domain shift (non-airline tweets)

| Input tweet | Sentiment | Confidence |
|---|---|---|
| I love this new phone | Positive | 0.85 |
| This pizza was terrible | Negative | 0.77 |
| The election results were announced today | Neutral | 0.76 |
| The team won the match last night | Positive | 0.45 |

Clearly worded tweets are labeled correctly outside the training domain, but tweets that depend on topic knowledge receive low confidence. Use the confidence score to judge reliability.

---

## 9. Dataset and Sample Data

### Training dataset
**Twitter US Airline Sentiment** (Crowdflower). The file used is `Tweets.csv`: tweets about six US airlines collected in February 2015 and labeled positive, negative or neutral by human annotators.

| Property | Value |
|---|---|
| Rows / columns | 14,640 / 17 |
| Columns used | tweet_id, airline_sentiment (label), text, retweet_count, tweet_created |
| Duplicate tweets removed | 213 |
| Rows after cleaning | 14,427 |
| Class split after cleaning | negative 62.94%, neutral 21.19%, positive 15.87% |
| Train / test rows | 11,541 / 2,886 (stratified, seed 42) |
| Date range | 2015-02-17 to 2015-02-24 (about one week) |

**Dataset access instructions:** the raw dataset is not redistributed in this repository, in line with its license (attribution required, no commercial use). To retrain from scratch, place the `Tweets.csv` file in `data/raw/` (see [Section 5.3](#53-reproduce-all-results-from-a-clean-clone)). This is **not needed to run the application**, because the trained vectorizer and the primary model are already included in `models/`.

### Sample demo file
`data/sample/sample_tweets.csv` contains **300 real tweets taken from the test split**. The `tweet_id` and `text` columns are real. The **`likes`, `reposts` and `created_at` columns are simulated** with random numbers (seed 42, dates from 2026-11-02 for 21 days), because the airline dataset has no likes column and covers only one week. They exist only to demonstrate the Engagement and Time Trends pages and **must not be used for conclusions**. The true sentiment label is not included, because the application predicts it.

---

## 10. Models

| File | Description |
|---|---|
| `models/vectorizer.joblib` | Saved TF-IDF vectorizer (10,000 terms), fitted on training data only |
| `models/logreg.joblib` | Trained Logistic Regression model (app default) |
| `models/metrics.json`, `models/metrics_all_models.json` | Test-set metrics |
| `models/model_comparison.csv` | Four-model comparison table |
| `models/cv_results_logreg.csv`, `models/cv_results_comparison.csv` | Cross-validation results |
| `models/logreg_info.json`, `models/comparison_info.json` | Selected parameters and training times |

The KNN, Decision Tree and ANN model files (`knn.joblib`, `decision_tree.joblib`, `ann.joblib`) are not committed because of their size. They are rebuilt by `python -m src.train`. Their results are still available in the committed metric files and on the Model Performance page.

### Algorithm parameters

| Parameter | Value |
|---|---|
| Random seed | 42 (split, cross-validation and all models) |
| Split | Stratified 80/20: 11,541 training rows and 2,886 test rows |
| TF-IDF | Unigrams and bigrams, 10,000 features, min_df 2, sublinear term frequency |
| Logistic Regression | Multinomial, L2, class_weight balanced, max_iter 1000, best C = 1 (grid 0.5, 1, 2, 5) |
| Cross-validation | Stratified 5-fold, scored by macro-F1, training split only |
| KNN | Cosine distance, brute search, best k = 11 (grid 5, 11, 21) |
| Decision Tree | Balanced class weights, best max_depth = 40 (grid 10, 20, 40) |
| ANN | One hidden layer, 128 ReLU units, early stopping on 10% of training rows, max_iter 200 |

---

## 11. Testing

The project ships with **340 automated pytest tests** and **24 documented test cases**, all passing. They cover preprocessing, validation, features, models, evaluation, hashtags, engagement, trends, interface logic, performance, export and installation.

```bash
python -m pytest -q
```

- Edge-case input files are in `tests/data/` (`edge_empty.csv`, `edge_no_text_column.csv`, `edge_no_engagement.csv`, `edge_invalid_dates.csv`).
- The documented test cases with inputs, expected results and actual results are in `docs/test_case_table.csv`.
- Additional checks: no data leakage, 1,000 tweets cleaned and classified in about 0.05 s, reproducible results with fixed seed, no keys or passwords in the repository.

---

## 12. Limitations

- **Domain shift:** training tweets are all about US airlines from one week, so accuracy on other topics such as politics, sports or products can be lower.
- Neutral tweets are the hardest class to separate, and sarcasm and slang are not handled.
- Only English text is supported, and no live Twitter/X data is used.
- Human labels contain some noise.
- Findings describe the uploaded sample only, not all Twitter/X users. "Trending hashtags" means the most frequent hashtags in the uploaded data.
- The simulated engagement and date values in the sample file must not be used for conclusions.

---

## 13. Documentation and Demo Links

| Item | Location |
|---|---|
| Live deployment | https://tweetlens-python-ml.streamlit.app |
| Test case table | [`docs/test_case_table.csv`](docs/test_case_table.csv) |
| Exploratory analysis notebook | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) |
| Screenshots and figures | [`docs/screenshots/`](docs/screenshots/) |

### Dependencies
All dependencies are pinned in `requirements.txt`. The main libraries are scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0, Streamlit 1.68.0, Plotly 7.2.0, matplotlib 3.11.2 and pytest 9.2.0.