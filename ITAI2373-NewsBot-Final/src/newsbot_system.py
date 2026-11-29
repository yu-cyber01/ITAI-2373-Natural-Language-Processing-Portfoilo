
from src.conversation.query_processor import ContextualConversationalInterface
from src.conversation.response_generator import ResponseGenerator
from src.utils.export import ResultExporter


from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import ArticleTranslator
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.multilingual.cultural_context import CulturalContextAnalyzer

from src.analysis.sentiment_analyzer import track_sentiment_over_time
from src.analysis.entity_mapper import extract_relationships
import joblib

import logging
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.embeddings import SemanticSearchEngine
from src.language_models.generator import ContentEnhancer
import pandas as pd

from config.settings import NewsBot2Config

from src.data_processing.text_preprocessor import preprocess_text
from src.analysis.classifier import AdvancedNewsClassifier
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

        self.classifier = AdvancedNewsClassifier(
            self.config.classifier_path,
            self.config.vectorizer_path,
            confidence_threshold=self.config.confidence_threshold
        ) 

        self.dataset = None

        self.conversation = ContextualConversationalInterface(self)
        self.response_generator = ResponseGenerator(self)
        self.exporter = ResultExporter(self.config.results_dir)


        self.language_detector = LanguageDetector()
        self.translator = ArticleTranslator()
        self.cross_lingual_analyzer = CrossLingualAnalyzer(
            self, self.translator
        )
        self.cultural_analyzer = CulturalContextAnalyzer()

        self.summarizer = IntelligentSummarizer()
        self.search_engine = None
        self.content_enhancer = None
        self.topic_engine = None

        self.modules = {
            "language": self.detect_language,
            "translation": self.translate_article,
            "summary": self.summarize_article,
            "enhancement": self.enhance_article,
            "relationships": extract_relationships,
            "topics": self.analyze_topics,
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

    def load_topic_engine(self, method=None):
        """Load a previously trained topic model."""

        method = (method or self.config.topic_method).lower()

        if method not in ["lda", "nmf"]:
            raise ValueError("Method must be lda or nmf.")

        model_path = (
            self.config.models_dir /
            f"{method}_topic_model.joblib"
        )

        self.topic_engine = joblib.load(model_path)

        return self.topic_engine

    def analyze_topics(self, text):
        """Discover topics in an individual article."""

        if self.topic_engine is None:
            self.load_topic_engine()

        results = self.topic_engine.get_article_topics(text)

        topic_names = {
            "lda": {
                0: "Politics",
                1: "Business",
                2: "Sports",
                3: "Entertainment",
                4: "Technology"
            },
            "nmf": {
                0: "Sports",
                1: "Politics",
                2: "Technology",
                3: "Entertainment",
                4: "Business"
            }
        }

        names = topic_names[self.topic_engine.method]

        for result in results:
            result["topic_name"] = names[result["topic_id"]]

        return results

    def analyze_topic_trends(self, dated_articles):
        """Analyze topic coverage and detect trends."""

        if self.topic_engine is None:
            self.load_topic_engine()

        trends = self.topic_engine.track_topic_trends(
            dated_articles
        )

        insights = self.topic_engine.identify_topic_trends(
            trends
        )

        return {
            "method": self.topic_engine.method,
            "trends": trends,
            "insights": insights
        }


    def analyze_sentiment_trends(self, dated_articles):
        """Track sentiment changes over time."""
        return track_sentiment_over_time(dated_articles)


    def initialize_language_models(self):
        """Initialize semantic search when needed."""
        if self.search_engine is None:
            if self.dataset is None:
                self.load_dataset()

            engine = SemanticSearchEngine()
            engine.index_articles(self.dataset)

            self.search_engine = engine
            self.content_enhancer = ContentEnhancer(
                self.search_engine,
                self.summarizer
            )

    def summarize_article(self, text, max_sentences=3):
        """Generate an article summary."""
        return self.summarizer.summarize(text, max_sentences)

    def search_articles(self, query, top_k=5, expand=False):
        """Search articles with optional query expansion."""
        self.initialize_language_models()

        if expand:
            query = self.search_engine.expand_query(query)

        return self.search_engine.search(query, top_k)

    def enhance_article(self, text, top_k=3):
        """Generate a summary and related article recommendations."""
        self.initialize_language_models()
        return self.content_enhancer.enhance_article(text, top_k)


    def detect_language(self, text):
        """Automatically detect article language."""
        return self.language_detector.detect_language(text)

    def translate_article(self, text, target_language="en"):
        """Translate an article into the target language."""
        return self.translator.translate_text(text, target_language)

    def compare_articles(self, articles):
        """Compare news articles across languages."""
        return self.cross_lingual_analyzer.analyze_cross_lingual(
            articles
        )

    def analyze_cultural_context(self, text, region="Unknown"):
        """Extract cultural and regional references."""
        translation = self.translate_article(text)

        return self.cultural_analyzer.extract_cultural_context(
            text=translation["translated_text"],
            source_language=translation["source_language"],
            region=region
        )


    def chat(self, user_query):
        """Process a natural language query and generate a response."""
        result = self.conversation.process_query(user_query)
        return self.response_generator.generate_response(result)

    def reset_conversation(self):
        """Clear the current conversation."""
        self.conversation.reset_conversation()

    def export_conversation(self):
        """Export the most recent successful query results."""
        result = self.conversation.last_result

        if result is None:
            raise ValueError("No conversation results to export.")

        response = self.response_generator.generate_response(result)

        return {
            "csv": self.exporter.export_articles(result["articles"]),
            "report": self.exporter.export_response(response)
        }
