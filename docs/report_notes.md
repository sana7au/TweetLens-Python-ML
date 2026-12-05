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
