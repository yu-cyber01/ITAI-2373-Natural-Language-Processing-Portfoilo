
from pathlib import Path
import os


class NewsBot2Config:
    """Configuration management for NewsBot 2.0."""

    def __init__(self):

        # Project directories
        self.project_dir = Path(__file__).resolve().parent.parent
        self.data_dir = self.project_dir / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        self.models_dir = self.data_dir / "models"
        self.results_dir = self.data_dir / "results"

        # Dataset
        self.dataset_path = self.raw_data_dir / "BBC News Train.csv"

        # Midterm models
        self.classifier_path = self.models_dir / "classifier.joblib"
        self.vectorizer_path = self.models_dir / "tfidf_vectorizer.joblib"

        # NLP settings
        self.spacy_model = "en_core_web_sm"
        self.default_language = "en"

        # Topic modeling settings
        self.n_topics = 5
        self.topic_method = "nmf"
        self.random_state = 42

        # Classification settings
        self.confidence_threshold = 0.50

        # Sentiment settings
        self.positive_threshold = 0.05
        self.negative_threshold = -0.05

        # Processing limits
        self.max_article_length = 50000
        self.max_search_results = 5

        # Optional API configuration
        self.api_key = os.getenv("NEWSBOT_API_KEY")
        self.api_endpoint = os.getenv("NEWSBOT_API_ENDPOINT")

        # Create required directories
        self.create_directories()

    def create_directories(self):
        """Create required project directories."""

        for directory in [
            self.raw_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.results_dir
        ]:
            directory.mkdir(parents=True, exist_ok=True)
