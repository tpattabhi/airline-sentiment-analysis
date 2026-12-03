# Data: Twitter US Airline Sentiment

`Tweets.csv` is the file from the Kaggle dataset **Twitter US Airline Sentiment** (owner: Figure Eight, formerly
CrowdFlower; version 4, last updated 2019-10-16), unchanged.

- Source: <https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment>
- Original collection: CrowdFlower's "Data for Everyone" library. Tweets addressed to six major US airlines were
  collected in February 2015; crowd contributors labeled each tweet positive, neutral or negative and, for
  negative tweets, chose a reason (for example "Late Flight" or "Customer Service Issue").
- License: **CC BY-NC-SA 4.0** (Attribution–NonCommercial–ShareAlike), as stated on the Kaggle page. The file
  is redistributed here unchanged, for non-commercial academic use, with this attribution.
- SHA-256 of `Tweets.csv`: `ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e`
  (checked automatically by `sentiment.data.load_tweets`).

## Re-downloading the file

The copy in this folder is all you need. To fetch it again from Kaggle (no account needed at the time of
writing):

```bash
curl -L -o airline.zip https://www.kaggle.com/api/v1/datasets/download/crowdflower/twitter-airline-sentiment
unzip -o airline.zip Tweets.csv -d data/
shasum -a 256 data/Tweets.csv      # Windows: certutil -hashfile data\Tweets.csv SHA256
```

Or download the ZIP from the Kaggle page in a browser and extract `Tweets.csv` here. The archive also contains
`database.sqlite` (the same data), which is not used.

## Columns used

| Column | Meaning |
|---|---|
| `tweet_id` | Tweet identifier (some tweets appear more than once; see notebook Section 2) |
| `text` | Tweet text (the model input) |
| `airline_sentiment` | Label: negative / neutral / positive (the outcome) |
| `airline_sentiment_confidence` | Annotator confidence in the label (0.335–1) |
| `negativereason` | Reason chosen for negative tweets (descriptive analysis only) |
| `airline` | Airline the tweet is about. **Rows labeled "Delta" are tweets to @JetBlue** and are relabeled JetBlue in the analysis |
| `tweet_created` | Timestamp (16–24 February 2015) |

Other columns (user name, location, time zone, coordinates, gold labels, retweet count) are not used. The text
is public tweets, but it contains user handles; the analysis masks every handle as `@user`.
