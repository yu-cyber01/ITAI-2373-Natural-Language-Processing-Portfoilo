import pandas as pd
from src.language_models.summarizer import IntelligentSummarizer


class CrossLingualAnalyzer:
    """Compare news coverage across different languages."""

    def __init__(self, newsbot, translator):
        self.newsbot = newsbot
        self.translator = translator
        self.summarizer = IntelligentSummarizer()

    def analyze_cross_lingual(self, articles):
        """Translate and compare articles from different sources."""

        if len(articles) < 2:
            raise ValueError("Provide at least two articles.")

        results = []

        for article in articles:
            translation = self.translator.translate_text(
                article["text"]
            )

            text = translation["translated_text"]

            analysis = self.newsbot.analyze_article(
                text,
                analyses=[
                    "classification",
                    "sentiment",
                    "topics",
                    "entities"
                ]
            )

            classification = analysis["classification"]
            sentiment = analysis["sentiment"]
            topics = analysis["topics"]
            entities = analysis["entities"]

            results.append({
                "source": article["source"],
                "region": article["region"],
                "language": translation["source_language"],
                "original_text": article["text"],
                "translated_text": text,
                "word_count": len(text.split()),
                "category": classification.get("category", "Unknown"),
                "confidence": classification.get("confidence"),
                "sentiment": sentiment.get("sentiment_label", "Unknown"),
                "sentiment_score": sentiment.get("compound"),
                "main_topic": (
                    topics[0]["topic_name"]
                    if isinstance(topics, list) and topics
                    else "Unknown"
                ),
                "entities": (
                    list(dict.fromkeys(e["text"] for e in entities))
                    if isinstance(entities, list)
                    else []
                ),
                "summary": self.summarizer.summarize(text)
            })

        return pd.DataFrame(results)
