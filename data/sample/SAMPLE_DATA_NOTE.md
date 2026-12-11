# Sample data note

`sample_tweets.csv` is a demo file for TweetLens.

- **tweet_id and text:** 300 real tweets taken from the TEST split of the Twitter US Airline
  Sentiment dataset (Crowdflower, via Kaggle). The dataset license is noted in the project report.
- **likes, reposts and created_at are SIMULATED.** The airline dataset has no likes column and its
  dates cover only one week, so these three columns were generated with random numbers (seed 42)
  to demonstrate the Engagement and Time Trends pages. They are not real engagement data and must not
  be used for conclusions. Simulated dates run from 2026-11-02 for 21 days.
- The true sentiment label is not included. The app predicts it.
- Rebuild the file with: `python -m src.trends`
