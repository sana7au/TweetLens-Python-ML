# Report Notes

## Day 1
- Python version used: (write output of python --version)
- Environment: Windows 11, venv in .venv, VS Code, Git
- Decision: SVM replaced by Logistic Regression (permitted algorithm list); message sent to instructor on (date)
## Day 1 EDA (written by notebooks/01_eda.ipynb)
### EDA observations
- Negative tweets are the majority class (about 63%), so class_weight='balanced' is needed and accuracy alone would be misleading; macro-F1 is reported too.
- Tweets are short (median about 100 characters) and almost all contain @airline mentions, which are removed in preprocessing.
- All tweets are from about one week and about airlines only, so the model has a domain-shift limitation on other topics.
- Dataset: Twitter US Airline Sentiment (Crowdflower, via Kaggle), file Tweets.csv
- Source URL: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- License text (copy from the Kaggle page): You are free to:
Share — copy and redistribute the material in any medium or format
Adapt — remix, transform, and build upon the material
The licensor cannot revoke these freedoms as long as you follow the license terms.
Under the following terms:
Attribution — You must give appropriate credit, provide a link to the license, and indicate if changes were made. You may do so in any reasonable manner, but not in any way that suggests the licensor endorses you or your use.
NonCommercial — You may not use the material for commercial purposes.
ShareAlike — If you remix, transform, or build upon the material, you must distribute your contributions under the same license as the original.
No additional restrictions — You may not apply legal terms or technological measures that legally restrict others from doing anything the license permits.
Notices:
You do not have to comply with the license for elements of the material in the public domain or where your use is permitted by an applicable exception or limitation.

No warranties are given. The license may not give you all of the permissions necessary for your intended use. For example, other rights such as publicity, privacy, or moral rights may limit how you use the material.
- Rows: 14,640 | Columns: 17
- Columns used: tweet_id, airline_sentiment (label), text, retweet_count, tweet_created
- Class counts: positive 2,363 (16.1%), neutral 3,099 (21.2%), negative 9,178 (62.7%)
- Missing values in used columns: 0 | Blank text rows: 0
- Duplicate tweets (same text): 213 | Fully duplicated rows: 36
- Tweet length: mean 103.8 characters, median 114, max 186; mean 17.7 words
- Share of tweets with hashtag 16.2%, @mention 100.0%, URL 8.0%
- retweet_count: 13,873 tweets have 0; max 44
- Valid dates: 14,640 of 14,640; range 2015-02-17 to 2015-02-24
- No likes column in this dataset: the sample file will use simulated likes, reposts and dates (labeled simulated)
- Images saved: docs/screenshots/eda_class_distribution.png, docs/screenshots/eda_tweet_length.png

## Day 1 Preprocessing (written by python -m src.preprocess)
- Rows in: 14,640
- Removed, missing or blank text: 0
- Removed, duplicate tweets: 213
- Removed, empty after cleaning: 0
- Rows analyzed (saved to data/processed/clean.csv): 14,427
- Tweets containing a negation word: 4,730 | negations lost by cleaning: 0
- Hashtags are extracted before cleaning and stored in the 'hashtags' column

### Before / after examples (random sample, seed 42)
1. Before: @JetBlue so technically I could drive to JFK now and put in. Request for tomorrow's flight?
   After: so technically i could drive to jfk now and put in request for tomorrow's flight?
2. Before: @united why I won't check my carry on. Watched a handler throw this bag -- miss the conveyer belt -- sat there 10 min http://t.co/lyoocx5mSH
   After: why i won't check my carry on watched a handler throw this bag miss the conveyer belt sat there 10 min
3. Before: @SouthwestAir you guys are so clever 😃 http://t.co/qn5odUGFqK
   After: you guys are so clever
4. Before: @USAirways a year and every time with US Air something happens. I sat waiting for a re-scheduled flight for 10 hours then to say its
   After: a year and every time with us air something happens i sat waiting for a re scheduled flight for 10 hours then to say its
5. Before: @united 2nd time in a row I've been over charged by 100's of $$ on my plane ticket WHY? #united I shouldn't have to check my CC everytime
   After: 2nd time in a row i've been over charged by 100's of on my plane ticket why? united i shouldn't have to check my cc everytime
6. Before: @SouthwestAir Just DMed you my confirmation number.
   After: just dmed you my confirmation number


### Preprocessing observations
- Hashtags are extracted before cleaning because cleaning removes the # sign.
- Stop words are not removed, so negations such as not, no, never and n't are kept; the check reported 0 negations lost.
- Only English letters and digits are kept, which matches the English-only scope. Emojis are removed and listed as a limitation.


## Day 1 Validators and tests
- Upload validator: size cap 20 MB, empty-file check, utf-8 then latin-1 fallback, header aliases from Section 5.2, friendly ValidationError messages (no traceback in the UI)
- Invalid likes/reposts become 0 and are counted; invalid dates are kept and ignored by the Trends page only
- Blank text and duplicates are removed in preprocess, not in the validator
- First pytest run: (write the result of python -m pytest -q, for example "26 passed")
- Test cases covered: TC01 to TC08 (tests/test_preprocess.py, tests/test_validators.py)

### Day 1 summary (5 bullets)
- Environment: Windows 11, Python (version), venv, VS Code, Git, repo tweetlens-ai
- Dataset: Twitter US Airline Sentiment, (rows) tweets, negative about 63%
- Preprocessing: (rows_in) in, (rows_out) analyzed, 0 negations lost
- Validator and tests: TC01 to TC08 pass
- Decision: SVM replaced by Logistic Regression; instructor message sent on (date); reply: (write it when it arrives)

## Day 2 Features (written by python -m src.features)
- Split: stratified 80/20, seed 42; train 11,541 rows, test 2,886 rows (total 14,427)
- TF-IDF: ngram_range (1, 2), max_features 10,000, min_df 2, sublinear_tf True
- Vocabulary size: 10,000 terms, of which 6,959 are bigrams
- Matrix shapes: train (11541, 10000), test (2886, 10000); train matrix density 0.230%
- Vectorizer fitted on the training split only (TC09); test-only words are ignored
- Largest class-share gap between train/test and full data: 0.016 percentage points (limit 1.0) -> PASS (TC10)
- Class shares in percent:
  - negative: full 62.94, train 62.94, test 62.92
  - neutral: full 21.19, train 21.19, test 21.21
  - positive: full 15.87, train 15.87, test 15.87
- Files: data/processed/train.csv, data/processed/test.csv, models/vectorizer.joblib

### Day 2 Hour 1 observations
- The vectorizer is fitted on the training split only; the test split is only transformed (TC09 passes, test words not in training are ignored).
- Custom token_pattern keeps apostrophes inside words (don't, can't) and keeps ! and ?, because the default pattern would break "don't" into "don" and lose the negation.
- Bigrams capture short phrases such as "not good" and "no thanks" that single words miss.
- TF-IDF gives high weight to words that are frequent in one tweet but rare overall; sublinear_tf=True uses 1 + log(tf) so repeated words do not dominate.

## Day 2 Logistic Regression (written by python -m src.train)
- Model: multinomial Logistic Regression, class_weight balanced, L2 regularization, max_iter 1000, seed 42
- Cross-validation: 5-fold stratified on the training split only, scored by macro-F1; TF-IDF refitted inside every fold (no leakage)
- C grid: [0.5, 1, 2, 5]
- CV macro-F1 per C (mean +/- std):
  - C = 0.5: 0.7378 +/- 0.0094
  - C = 1: 0.7440 +/- 0.0086
  - C = 2: 0.7421 +/- 0.0076
  - C = 5: 0.7346 +/- 0.0075
- Best C: 1 (CV macro-F1 0.7440)
- Final model trained on 11,541 rows, 10,000 features; training time 2.81 s; solver iterations used 60
- Class order inside the model: ['negative', 'neutral', 'positive']
- Files: models/logreg.joblib, models/logreg_info.json, models/cv_results_logreg.csv
- The test split was not used in this step (it is used once, in evaluate.py)

### Day 2 Hour 2 observations
- CV used a Pipeline (TF-IDF + Logistic Regression), so the vectorizer is refitted inside every fold and the validation part never leaks into the vocabulary or IDF weights.
- C was chosen by macro-F1, not accuracy, because negative tweets are about 63% of the data. Best C: (write your value) with CV macro-F1 (write your value).
- class_weight='balanced' gives neutral and positive tweets a larger weight during training.
- Probabilities from the softmax add up to 1 for every row (TC11 passes) and become the confidence score in the UI.
- Top words per class (from Step 4) make sense: (write 2 or 3 examples you saw).

## Day 2 Evaluation (written by python -m src.evaluate)
- Model: Logistic Regression (best C 1.0), evaluated once on the unseen test split (2,886 tweets)
- Accuracy 0.7911 (target 0.75) | macro-F1 0.7479 (target 0.65) | weighted-F1 0.7956 -> targets MET
- Macro precision 0.7327 | macro recall 0.7679
- Per class (precision / recall / F1 / support):
  - negative: 0.8993 / 0.8260 / 0.8611 / 1,816
  - neutral: 0.6046 / 0.6895 / 0.6443 / 612
  - positive: 0.6942 / 0.7882 / 0.7382 / 458
- Confusion matrix (rows = true, columns = predicted, order ['negative', 'neutral', 'positive']):
  - negative: [1500, 230, 86]
  - neutral: [117, 422, 73]
  - positive: [51, 46, 361]
- Misclassified tweets: 603 of 2,886
- Most frequent mistakes (true -> predicted: count):
  - negative -> neutral: 230
  - neutral -> negative: 117
  - negative -> positive: 86
  - neutral -> positive: 73
- Files: models/metrics.json, docs/screenshots/confusion_matrix_logreg.png, data/processed/misclassified_logreg.csv (local only)

### Day 2 Hour 3 observations
- The most frequent mistake is (your top pair from the output), which fits the idea that neutral tweets are the hardest class because they have few strong sentiment words.
- Several errors are sarcasm or polite complaints (example number X), which is a stated limitation because advanced sarcasm detection is out of scope.
- Some errors look like debatable human labels (example number Y), so part of the error comes from annotation noise, not only from the model.

## Day 2 Comparison Models (written by python -m src.train)
- Same train split and same saved TF-IDF vectorizer as Logistic Regression; the test split was not used for training or tuning
- KNN: cosine distance, k chosen from [5, 11, 21] by 5-fold CV (macro-F1)
- Decision Tree: balanced class weights, max_depth chosen from [10, 20, 40] by 5-fold CV (macro-F1)
- ANN (MLPClassifier): one hidden layer of 128 ReLU units, early stopping; no class weights (not supported by MLPClassifier)
- CV macro-F1 per setting (mean +/- std):
  - KNN, n_neighbors = 5: 0.6355 +/- 0.0108
  - KNN, n_neighbors = 11: 0.6475 +/- 0.0103
  - KNN, n_neighbors = 21: 0.6378 +/- 0.0055
  - Decision Tree, max_depth = 10: 0.5290 +/- 0.0154
  - Decision Tree, max_depth = 20: 0.5824 +/- 0.0058
  - Decision Tree, max_depth = 40: 0.6062 +/- 0.0019
- Final models (setting, training time on the full training split):
  - KNN: k=11, cosine distance, 0.19 s
  - Decision Tree: max_depth=40, balanced, 6.23 s
  - ANN: 128 ReLU units, early stopping, 112.52 s, 16 iterations
- Files: models/knn.joblib, models/decision_tree.joblib, models/ann.joblib (local only, rebuilt by python -m src.train), models/comparison_info.json, models/cv_results_comparison.csv

## Day 2 Model Comparison (written by python -m src.evaluate)
- All four models evaluated once on the same unseen test split (4 models, same TF-IDF features, same metrics)
- Per model (accuracy / macro-F1 / training time / prediction time / setting):
  - Logistic Regression: 0.7911 / 0.7479 / 2.81 s / 0.00 s / C=1, balanced
  - KNN: 0.7464 / 0.6621 / 0.19 s / 1.52 s / k=11, cosine distance
  - Decision Tree: 0.6386 / 0.5988 / 6.23 s / 0.00 s / max_depth=40, balanced
  - ANN: 0.8046 / 0.7471 / 112.52 s / 0.08 s / 128 ReLU units, early stopping
- Highest macro-F1: Logistic Regression
- No model beats Logistic Regression by more than 3 points of macro-F1, so Logistic Regression stays the app default
- Files: models/model_comparison.csv, models/metrics_all_models.json, docs/screenshots/model_comparison.png

### Day 2 Hour 4 observations
- Ranking by macro-F1: (your order). Logistic Regression macro-F1 (value) vs best other model (name, value); difference (value) points.
- KNN has almost no training time but the largest prediction time (value s), because it compares each tweet with every training tweet.
- Decision Tree is (weaker/similar) because trees split on single words and handle 10,000 sparse TF-IDF features poorly.
- ANN is (similar/slightly better) but needed (value s) to train and gives no class weighting; Logistic Regression stays the default because (your reason: speed, probabilities, easy to explain).

## Day 3 Prediction (written by python -m src.predict)
- Models available for prediction: Logistic Regression, KNN, Decision Tree, ANN (default: Logistic Regression)
- Vectorizer and 4 models loaded once in 0.14 s and cached in memory
- Columns added to a table: sentiment, confidence, prob_negative, prob_neutral, prob_positive
- Label = class with the highest probability; confidence = that probability
- Uploaded text is cleaned with the same clean_text function and the same saved TF-IDF vectorizer as training
- TC12 (hand-written tweets, Logistic Regression): PASS
- TC11 (1,000 rows, every model, three probabilities sum to 1): PASS
- Speed, 1,000 raw tweets cleaned and classified end to end (model loading excluded):
  - Logistic Regression: 0.05 s
  - KNN: 0.35 s
  - Decision Tree: 0.05 s
  - ANN: 0.06 s
- Hand-written examples with Logistic Regression (kind: label, confidence):
  - clearly positive: positive, 1.00
  - clearly negative: negative, 0.97
  - neutral: neutral, 0.87

### Day 3 Hour 1 observations
- Prediction reuses clean_text and the saved TF-IDF vectorizer, so uploaded tweets get the same treatment as training tweets; the vectorizer is only transformed, never refitted.
- Label is the class with the highest probability and confidence is that probability, so the two always agree.
- 1,000 raw tweets took (write your Logistic Regression time) s with Logistic Regression; KNN was the slowest at (write your KNN time) s because it compares each tweet with every training tweet.
- Friendly errors cover empty text, text with only links or mentions, and over-long text (TC21).
- Neutral example result: (write what the neutral tweet got and its confidence).

## Day 3 Hashtags (written by python -m src.hashtags)
- Hashtags are extracted from the raw text with a case-insensitive regular expression (#A and #a are one hashtag); numbers such as #1 are ignored
- Counting rule: every occurrence counts; the 'tweets' column shows in how many tweets a hashtag appears
- 'Trending' means most frequent in the uploaded dataset, not platform-wide trends
- TC14 (#A, #a, #B gives a = 2, b = 1): PASS
- TC15 (no hashtags gives an empty result and a friendly message): PASS
- Demo on the 14,427 cleaned training tweets (predicted sentiment from Logistic Regression), analysis time 0.199 s:
  - Tweets with at least one hashtag: 2,231 of 14,427 (15.5%)
  - Hashtag occurrences: 3,306 | unique hashtags: 1,888
  - Top hashtags (hashtag: count in tweets):
    - #destinationdragons: 81 in 81 tweets
    - #fail: 68 in 67 tweets
    - #jetblue: 48 in 48 tweets
    - #unitedairlines: 45 in 45 tweets
    - #customerservice: 36 in 36 tweets

### Day 3 Hour 2 observations
- Hashtags are read from the raw text because cleaning removes the # sign; matching is case-insensitive, so #A and #a count together (TC14).
- Only (write your share)% of the training tweets contain a hashtag, so the hashtag views are most useful for datasets where hashtags are common.
- Top hashtags in this dataset: (write your top 3). They describe this sample only, not platform-wide trends.
- A dataset without hashtags returns an empty table and a friendly message instead of an error (TC15).
- The sentiment split shows which hashtags are mostly negative or positive; its totals equal the plain counts.

## Day 3 Trends and Sample Data (written by python -m src.trends)
- Trends: sentiment counts per day or per week (weeks start Monday), dates converted to UTC, only valid timestamps counted; empty periods are shown as zero
- Rows with a missing or invalid date are ignored on the Trends page only and reported in a note (TC18)
- No date column or no valid date gives an information message, not an error
- TC18 (valid and invalid dates mixed): PASS
- Sample file: data/sample/sample_tweets.csv, 300 tweets from the test split; likes, reposts and dates are SIMULATED (seed 42, dates from 2026-11-02 for 21 days); true sentiment label not included
- Sample file through the whole pipeline in 0.59 s: 300 of 300 rows analyzed, 300 valid dates, trends days 21
- Edge files (tests/data): all 4 run without a crash
  - edge_empty.csv: friendly message: The file is empty. Please upload a CSV that contains tweets.
  - edge_no_text_column.csv: friendly message: No text column found. The file needs a column named one of: text, tweet, content, full_text. Columns found in your file: tweet_id, comment, likes.
  - edge_no_engagement.csv: processed, 8 rows, engagement available = False, valid dates 8, invalid dates 0
  - edge_invalid_dates.csv: processed, 8 rows, engagement available = True, valid dates 5, invalid dates 3

### Day 3 Hour 4 observations
- The sample file uses real test-split tweets with SIMULATED likes, reposts and dates (seed 42); this is stated in data/sample/SAMPLE_DATA_NOTE.md, and must also be stated in the README and the report.
- Trends use UTC dates, weeks start on Monday, and empty days are shown as zero so the chart has no misleading gaps.
- Rows with invalid dates are ignored on the Trends page only (TC18); all other pages still use them.
- The four edge files (empty, no text column, no engagement columns, invalid dates) all gave friendly results and no crash (NFR-05).
- Day 3 summary: all analysis modules (predict, hashtags, engagement, trends) now have tests; Day 4 builds the user interface on top of them.

## Day 3 Engagement (written by python -m src.engagement)
- Likes and reposts are normalized to whole non-negative numbers; invalid values become 0
- Engagement of a tweet = likes + reposts (only the columns that exist are added)
- A file without likes and reposts columns gives an information message, not an error
- TC16 (4 rows with known likes and reposts, totals/means/medians equal hand calculation): PASS
- TC17 (no likes or reposts columns gives 'not available', no error): PASS
- Demo on the 14,427 training tweets (retweet_count mapped to reposts; this dataset has no likes column), analysis time 0.022 s:
  - reposts: total 1,207, mean 0.0837, median 0, max 44, tweets above zero 764
  - Note shown on the page: No likes column was found, so only reposts is summarized.
  - Average per tweet by predicted sentiment:
    - negative: 8,268 tweets, reposts 0.0873
    - neutral: 3,579 tweets, reposts 0.0863
    - positive: 2,580 tweets, reposts 0.0682


    ## Day 4 Interface
### Day 4 Hour 1 (theme and app skeleton)
- Theme: black #121212 background, charcoal #262220 sidebar and cards, cream #F5EBE0 text, caramel #C68B59 accent; sentiment colors fixed everywhere: positive skin #F2D3B8, neutral gray #8A8A8A, negative brown #A5673F
- Colors are stored once in src/theme.py and once in .streamlit/config.toml; a test checks that both agree (NFR-10); contrast tests check that text and chart colors are readable on the dark background
- Navigation: st.navigation in app.py with 9 entries (Home plus the 8 pages of the plan); one list of pages (PAGES in src/theme.py)
- Session state: results, source_name, is_sample, model_name, load_sample_requested; pages without data show a friendly message through require_results (no traceback)
- Upload cap of 20 MB is set in .streamlit/config.toml (NFR-15) and equals MAX_UPLOAD_MB in config.py
- Home page has a 3-step guide and quick-start buttons: a new user reaches the upload page in one click (NFR-04)

### Day 4 Hour 2 (Upload and Analyze page)
- Page flow: choose data (upload or sample button), validate, clean, TF-IDF, predict with a spinner, data-quality cards, preview table; results stored in session state for the other pages
- Data-quality cards: rows in, blank text, duplicates, empty after cleaning, rows analyzed; the caption shows in - removed = analyzed (FR-07)
- Caching: st.cache_resource loads the vectorizer and the chosen model once; st.cache_data caches the analysis per file and model, so filters never re-process the file (plan Section 9.3)
- Errors: validation problems are shown as readable messages (TC05); any unexpected error becomes a generic message, never a traceback (NFR-05)
- Model selector offers Logistic Regression (default), KNN, Decision Tree and ANN; changing it analyzes the loaded file or sample again (FR-11)
- The loaded data survives visits to other pages because it is stored in session state; the uploader itself empties when the page is left
- Sample file path and the 4 edge files were tried in the browser: (write what you saw, for example "no text column gave the friendly message, no traceback")
- Time for the sample file: (write the seconds shown in the green message)

### Day 4 Hour 3 (Sentiment Dashboard)
- Page content: 4 KPI cards (total, % positive, neutral, negative), donut chart, confidence histogram stacked by class, searchable tweet table; a caption under each chart
- Filters (sidebar): sentiment multi-select, confidence range slider, keyword box, reset button; one filtered table feeds the cards, both charts and the tweet table, so everything updates together without a page reload (FR-13, FR-14, FR-28)
- Logic is in src/dashboard.py (filter_tweets, percentages, sentiment_summary, kpis, table_view); the page only draws
- Percentages use the largest-remainder method on tenths of a percent, so the three classes always total exactly 100.0 (TC19)
- Keyword search is case-insensitive and literal (characters such as ? are not patterns); confidence is the highest class probability, so the slider range starts near 0.33 in practice
- Browser check on the sample file: (write what you saw, for example "removing negative dropped the total from N to M and the donut lost its brown slice")
- Low-confidence share on the sample: (write the percentage shown under the histogram)

### Day 4 Hour 4 (Hashtags and Engagement pages)
- Hashtags page: 3 KPI cards, Top-N slider, search box, bar chart of the counts, stacked sentiment bars for the same hashtags, ranking table; the search and the slider update charts and table together (FR-15, FR-16, FR-28)
- Stacked bar totals equal the plain counts because both charts use the same hashtag list (helper sentiment_counts_for in src/hashtags.py)
- Engagement page: metric selector (likes, reposts, engagement = likes + reposts), KPI cards (total, mean, median, highest), average per tweet by sentiment, summary table, top engaged tweets with a slider (FR-17 to FR-19)
- Missing data: no hashtags, no search match, no likes or reposts columns, or all values 0 all show information messages, never errors (FR-20, TC15, TC17)
- Wording on the pages: 'frequent' means frequent in the uploaded data, not platform-wide; the sample-only footer is on every page (NFR-13)
- Browser check: (write what you saw, for example "edge_no_engagement.csv showed the information message on Engagement and still showed #fail on Hashtags")
- Top hashtag on the sample file: (write it) with (count) uses; share of tweets with a hashtag: (write the percentage from the KPI card)


## Day 5 Finish and QA
### Day 5 Hour 1 (Time Trends, Live Predictor, Model Performance)
- Time Trends: Day/Week toggle line chart (weeks start Monday, UTC), 4 KPI cards, numbers table; tweets with an invalid date are ignored on this page only and counted in a note; no date column or no valid date shows an information message (FR-20, FR-21, TC18)
- Live Predictor: text box with 3 example buttons, predicted label, confidence, probability bars for the three classes, model selector; empty text asks for text, a text with only links gives a warning, a 300-character text works (FR-11, FR-22, TC21)
- Model Performance: model dropdown, accuracy and macro precision/recall/F1 cards with target notes, per-class table, confusion matrix heatmap, comparison table and chart; values are read from metrics.json and metrics_all_models.json, so the page equals the files (FR-23, FR-24, TC13)
- Without metrics_all_models.json the page shows only Logistic Regression, which is what the Streamlit Cloud deployment contains
- Non-airline tweets tried in the Live Predictor (write what you saw): "I love this new phone" -> (label, confidence); "The election results were announced today" -> (label, confidence); "This pizza was terrible" -> (label, confidence). This is the domain-shift limitation of the report
- Neutral example result: (write label and confidence); Sample file trend: (write first and last date and the busiest day)

### Day 5 Hour 2 (download, About and Help, polish)
- Results download: all analyzed tweets with the original columns, then sentiment, confidence and the three probabilities; internal columns clean_text and hashtags are left out; rows removed as blank or duplicate are not included (FR-25, TC23)
- The file is UTF-8 with BOM so Excel shows emojis and accents; text cells starting with = + - get a leading apostrophe to prevent CSV formula injection; the exported file can be uploaded again
- A second download on the Sentiment Dashboard exports only the tweets that match the sidebar filters
- Template CSV (FR-31): headers text, likes, reposts, created_at, tweet_id with 3 example rows; it passes the validator
- About and Help page (FR-29, NFR-13): CSV format table, template download, how it works (6 stages), limitations, model results from metrics.json, team and course details, repository link
- Limits shown to the user: English only, sample-only findings, 'trending' means frequent in the uploaded data, no live X data, domain shift, 20 MB upload cap (about 50,000 tweets), tested up to 20,000 rows, files processed in memory
- All 4 edge files tried in the browser: (write what you saw, for example "empty and no text column showed red messages, the other two loaded")
- Excel check of the downloaded file: (write what you saw, for example "300 rows, columns in the right order, emojis fine")

## Day 5 Test Cases (written by python -m src.testcases)
- Test cases: 24 (23 PASS, 1 PENDING)
- Automated tests collected by pytest: 340 (python -m pytest -q must show all passed; NFR-11 asks for at least 20)
- TC24 is a manual test (clean virtual environment, Day 5 Hour 4); its result is read from docs/manual_test_results.json

| TC | Area | Module | Input | Expected result | Actual result | Status |
| --- | --- | --- | --- | --- | --- | --- |
| TC01 | Preprocess | M03 | Check this https://t.co/abc @United #Delayed!! | No URL or mention; lower-case; the word delayed is kept | 'check this delayed!!' | PASS |
| TC02 | Preprocess | M03 | not happy with the service | The word not is still present | 'not happy with the service' | PASS |
| TC03 | Preprocess | M03 | File with repeated identical tweets | Duplicates removed; removed count reported | removed_duplicates=2, rows_out=2 | PASS |
| TC04 | Preprocess | M03 | Rows with blank or missing text | Rows dropped; count reported | removed_missing=3, rows_out=1 | PASS |
| TC05 | Validator | M04 | CSV with no text column | Friendly error listing accepted column names | No text column found. The file needs a column named one of: text, tweet, content, full_text. Columns found in your file: tweet_id, comment. | PASS |
| TC06 | Validator | M04 | Headers named tweet and retweets | Mapped to text and reposts | mapped_columns={'text': 'tweet', 'reposts': 'retweets'} | PASS |
| TC07 | Validator | M04 | Empty CSV file | Message that the file is empty | The file is empty. Please upload a CSV that contains tweets. | PASS |
| TC08 | Validator | M04 | File saved in latin-1 encoding | Loads without crash | loaded with encoding latin-1, text 'café is nice' | PASS |
| TC09 | Features | M05 | Fit vectorizer; inspect vocabulary | Vocabulary built from training data only; test words not in training are ignored | vocabulary ['bad', 'good', 'service']; test-only word 'zebra' ignored; matrix shape (2, 3) | PASS |
| TC10 | Features | M05 | Stratified split | Class proportions in train and test within 1% of full data | real data: largest class-share gap 0.016 points (limit 1) | PASS |
| TC11 | Model | M06, M09 | Predict probabilities for 100 rows | Each row's 3 probabilities sum to 1 | 100 rows, probability sums between 1.000000 and 1.000000 | PASS |
| TC12 | Model | M09 | Obviously positive and obviously negative sentences | Predicted as positive and negative respectively | positive sentence -> positive (1.00); negative sentence -> negative (0.98) | PASS |
| TC13 | Evaluate | M07 | Compare metrics.json with scikit-learn recomputation | Same accuracy; confusion matrix sums to test size | accuracy saved 0.7911, recomputed 0.7911; confusion matrix total 2,886 = test size 2,886 | PASS |
| TC14 | Hashtags | M10 | Tweets with #A, #a and #B | a counted twice, b once (case-insensitive) | {'a': 2, 'b': 1} | PASS |
| TC15 | Hashtags | M10 | Tweets with no hashtags | Empty result and a friendly message | empty result = True; message: No hashtags were found in the analyzed tweets, so there is nothing to rank here. | PASS |
| TC16 | Engagement | M11 | 4 rows with known likes and reposts | Totals, means and medians equal hand calculation | (total, mean, median) per metric: {'likes': (16, 4.0, 3.0), 'reposts': (4, 1.0, 1.0), 'engagement': (20, 5.0, 4.0)} | PASS |
| TC17 | Engagement | M11, M16 | File with no likes or reposts columns | Information message, no error | available=False; message: This file has no likes or reposts columns, so the engagement views are skipped. Add a likes and/or reposts column (see the About and Help pag... | PASS |
| TC18 | Trends | M12, M17 | Valid and invalid dates mixed | Valid dates grouped correctly; invalid ignored with a note | day counts [('2026-11-02', 2, 0, 1, 3), ('2026-11-03', 0, 1, 0, 1)]; valid dates 4; invalid dates ignored 2 | PASS |
| TC19 | UI | M15 | Upload sample file | KPI counts equal row count; percentages total 100 | KPI tweets 300 (rows 300); percentages total 100.0 | PASS |
| TC20 | UI | M15 | Change sentiment filter and keyword | Charts and table update at once; counts correct | sentiment filter 'negative': 2 tweets in cards, 2 table rows; keyword 'thanks': 2 tweets in cards, 2 table rows | PASS |
| TC21 | UI | M17 | Live Predictor with empty text and with a 300-character text | Empty: asks for text. Long: returns a prediction | empty text -> asks for text: True; 300-character text -> prediction 'Positive' | PASS |
| TC22 | Performance | M20 | 5,000-row CSV | Full analysis in 10 seconds or less | 5,000 of 5,000 rows analyzed in 0.36 s (limit 10 s, models already loaded) | PASS |
| TC23 | Export | M18 | Download results | CSV contains original columns plus sentiment and confidence | 300 rows; columns ['tweet_id', 'text', 'likes', 'reposts', 'created_at', 'sentiment', 'confidence', 'prob_negative', 'prob_neutral', 'prob_positive'] | PASS |
| TC24 | Install | M20, M24 | New virtual environment from requirements.txt (manual test) | App starts and all pages open without error | Not run yet (manual test, Day 5 Hour 4). requirements.txt lists all libraries. | PENDING |
<!-- end test case table -->


### Day 5 Hour 3 (test suite)
- Automated tests: (write the line from pytest, for example "287 passed in 160 s"); NFR-11 asks for at least 20
- Test files: preprocess, validators, features (no leakage), train, evaluate, comparison, predict, hashtags, engagement, trends, theme, upload page, dashboard, hashtag and engagement pages, trends/predictor/performance pages, export and About page, suite gaps, test cases
- Leakage evidence: vectorizer fitted on the training split only (TC09); transforming other texts never changes the fitted vocabulary or IDF weights; the saved vectorizer equals a refit on train.csv; train and test tweet ids do not overlap; fitting on train plus test would change the IDF weights
- 24 test cases (TC01 to TC24) run as code with python -m src.testcases; the table with input, expected result, actual result and status is in this file and in docs/test_case_table.csv
- Result of the table run: (write the summary line, for example "23 PASS, 1 PENDING"); TC24 is manual and is finished in Day 5 Hour 4
- Limits tested: 5,000 rows in (write the seconds from TC22) s (limit 10 s); 20,000 rows processed (NFR-15)
- Code quality checks as tests: every module and page has a docstring (NFR-07); no hard-coded secrets and .gitignore protects .env, secrets and raw data (NFR-08)
- Test results are about behavior of this sample and this model only