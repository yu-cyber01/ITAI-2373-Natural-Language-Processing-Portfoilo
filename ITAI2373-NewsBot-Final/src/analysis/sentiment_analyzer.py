
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

# Initialize VADER sentiment analyzer
sia = SentimentIntensityAnalyzer()


def analyze_sentiment(text):
    """Analyze sentiment using VADER sentiment analyzer."""

    if pd.isna(text) or not text:
        return {
            'compound': 0,
            'pos': 0,
            'neu': 1,
            'neg': 0,
            'sentiment_label': 'neutral'
        }

    # Calculate sentiment scores
    scores = sia.polarity_scores(str(text))

    # Interpret sentiment scores
    if scores['compound'] >= 0.05:
        scores['sentiment_label'] = 'positive'
    elif scores['compound'] <= -0.05:
        scores['sentiment_label'] = 'negative'
    else:
        scores['sentiment_label'] = 'neutral'

    return scores

def track_sentiment_over_time(articles_with_dates,
                              frequency="M"):
    """Track average sentiment by category over time."""

    data = articles_with_dates.copy()

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    data = data.dropna(subset=["Date", "Text"])

    if "compound" not in data.columns:
        data["compound"] = data["Text"].apply(
            lambda text: analyze_sentiment(text)["compound"]
        )

    data["Period"] = data["Date"].dt.to_period(frequency)

    timeline = data.pivot_table(
        index="Period",
        columns="Category",
        values="compound",
        aggfunc="mean"
    )

    return timeline
