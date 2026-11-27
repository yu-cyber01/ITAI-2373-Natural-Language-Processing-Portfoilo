
import logging
import pandas as pd

from config.settings import NewsBot2Config

from src.data_processing.text_preprocessor import preprocess_text
from src.analysis.classifier import NewsClassifier
from src.analysis.sentiment_analyzer import analyze_sentiment
from src.analysis.ner_extractor import extract_entities
from src.analysis.linguistic_analyzer import (
    analyze_pos_patterns,
    extract_syntactic_features,
    extract_action_patterns
)


class NewsBot2System:
    """Central controller for NewsBot 2.0."""

    def __init__(self, config=None):

        self.config = config or NewsBot2Config()
        self.logger = logging.getLogger(__name__)

        self.classifier = NewsClassifier(
            self.config.classifier_path,
            self.config.vectorizer_path
        )

        self.dataset = None

        self.modules = {
            "classification": self.classify_article,
            "sentiment": analyze_sentiment,
            "entities": extract_entities,
            "pos": analyze_pos_patterns,
            "syntax": extract_syntactic_features,
            "actions": extract_action_patterns
        }

        self.logger.info("NewsBot 2.0 initialized successfully.")

    def load_dataset(self):
        """Load the primary news dataset."""

        self.dataset = pd.read_csv(self.config.dataset_path)

        return self.dataset

    def classify_article(self, text):
        """Preprocess and classify an article."""

        processed_text = preprocess_text(text)

        if not processed_text:
            raise ValueError("No usable text after preprocessing.")

        return self.classifier.predict_with_confidence(
            processed_text
        )

    def available_modules(self):
        """Return currently available analysis capabilities."""

        return list(self.modules.keys())

    def analyze_article(self, text, analyses=None):
        """Run only the requested analysis capabilities."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Article must contain valid text.")

        if len(text) > self.config.max_article_length:
            raise ValueError("Article exceeds maximum length.")

        if analyses is None:
            analyses = self.available_modules()

        if isinstance(analyses, str):
            analyses = [analyses]

        results = {}

        for analysis in analyses:

            if analysis not in self.modules:
                results[analysis] = {
                    "error": "Unsupported analysis"
                }
                continue

            try:
                results[analysis] = self.modules[analysis](text)

            except Exception as error:
                self.logger.error(
                    f"{analysis} failed: {error}"
                )

                results[analysis] = {
                    "error": str(error)
                }

        return results
