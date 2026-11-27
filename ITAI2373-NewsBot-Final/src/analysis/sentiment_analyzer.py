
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
