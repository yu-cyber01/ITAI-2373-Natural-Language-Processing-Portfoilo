
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from sklearn.decomposition import (
    LatentDirichletAllocation,
    NMF
)

from src.data_processing.text_preprocessor import preprocess_text


class TopicDiscoveryEngine:
    """Discover topics using LDA or NMF."""

    def __init__(self, n_topics=5, method="lda",
                 random_state=42):

        self.n_topics = n_topics
        self.method = method.lower()
        self.random_state = random_state
        self.is_fitted = False

        vectorizer_settings = {
            "max_features": 5000,
            "min_df": 5,
            "max_df": 0.95,
            "ngram_range": (1, 2)
        }

        if self.method == "lda":

            self.vectorizer = CountVectorizer(
                **vectorizer_settings
            )

            self.model = LatentDirichletAllocation(
                n_components=self.n_topics,
                max_iter=20,
                random_state=self.random_state
            )

        elif self.method == "nmf":

            self.vectorizer = TfidfVectorizer(
                **vectorizer_settings
            )

            self.model = NMF(
                n_components=self.n_topics,
                init="nndsvda",
                max_iter=500,
                random_state=self.random_state
            )

        else:
            raise ValueError("Method must be 'lda' or 'nmf'.")

    def fit_topics(self, documents, preprocessed=False):
        """Discover topics from a collection of articles."""

        if preprocessed:
            processed_documents = list(documents)
        else:
            processed_documents = [
                preprocess_text(text)
                for text in documents
            ]

        processed_documents = [
            text for text in processed_documents
            if text.strip()
        ]

        if not processed_documents:
            raise ValueError("No usable documents.")

        self.document_matrix = self.vectorizer.fit_transform(
            processed_documents
        )

        self.document_topics = self.model.fit_transform(
            self.document_matrix
        )

        self.is_fitted = True

        return self.get_topic_keywords()

    def get_topic_keywords(self, n_words=10):
        """Return the most important words for each topic."""

        if not self.is_fitted:
            raise ValueError("Topic model must be fitted first.")

        feature_names = self.vectorizer.get_feature_names_out()

        topics = []

        for topic_id, weights in enumerate(self.model.components_):

            indices = np.argsort(weights)[::-1][:n_words]

            topics.append({
                "topic_id": topic_id,
                "keywords": [
                    str(feature_names[i]) for i in indices
                ]
            })

        return topics

    def get_article_topics(self, article_text):
        """Return the topic distribution for an article."""

        if not self.is_fitted:
            raise ValueError("Topic model must be fitted first.")

        processed_text = preprocess_text(article_text)

        features = self.vectorizer.transform([processed_text])

        if features.nnz == 0:
            raise ValueError("No recognized words in the article.")

        scores = self.model.transform(features)[0]

        total = scores.sum()

        if total == 0:
            raise ValueError("No meaningful topic weights found.")

        scores = scores / total

        ranked_indices = np.argsort(scores)[::-1]

        return [
            {
                "topic_id": int(i),
                "score": float(scores[i])
            }
            for i in ranked_indices
        ]

    def visualize_topics(self, n_words=10):
        """Visualize the most important words for each topic."""

        import matplotlib.pyplot as plt

        if not self.is_fitted:
            raise ValueError("Topic model must be fitted first.")

        feature_names = self.vectorizer.get_feature_names_out()

        fig, axes = plt.subplots(
            self.n_topics,
            1,
            figsize=(10, 3 * self.n_topics),
            squeeze=False
        )

        for topic_id, weights in enumerate(self.model.components_):

            indices = np.argsort(weights)[-n_words:]

            words = feature_names[indices]
            values = weights[indices]

            ax = axes[topic_id, 0]

            ax.barh(words, values)
            ax.set_title(f"Topic {topic_id}")
            ax.set_xlabel("Keyword Weight")

        fig.suptitle(
            f"{self.method.upper()} Topic Keywords",
            fontsize=16
        )

        plt.tight_layout()
        plt.show()

    def track_topic_trends(self, articles_with_dates,
                           frequency="M"):
        """Track discovered topic coverage over time."""

        if not self.is_fitted:
            raise ValueError("Topic model must be fitted first.")

        data = articles_with_dates.copy()

        if not {"Text", "Date"}.issubset(data.columns):
            raise ValueError("Text and Date columns are required.")

        data["Date"] = pd.to_datetime(
            data["Date"], errors="coerce"
        )

        data = data.dropna(subset=["Date", "Text"])

        if data.empty:
            raise ValueError("No valid dated articles.")

        if "processed_text" in data.columns:
            documents = data["processed_text"]
        else:
            documents = data["Text"].apply(preprocess_text)

        features = self.vectorizer.transform(documents)

        topic_scores = self.model.transform(features)

        # Exclude articles without meaningful topic weights
        valid = (
            (features.getnnz(axis=1) > 0)
            & (topic_scores.sum(axis=1) > 0)
        )

        data = data.loc[valid].copy()
        topic_scores = topic_scores[valid]

        if data.empty:
            raise ValueError("No recognizable topics found.")

        data["Topic"] = np.argmax(topic_scores, axis=1)

        data["Period"] = data["Date"].dt.to_period(frequency)

        # Count articles per topic and period
        topic_counts = pd.crosstab(
            data["Period"],
            data["Topic"]
        )

        topic_counts = topic_counts.reindex(
            columns=range(self.n_topics),
            fill_value=0
        ).sort_index()

        # Calculate percentage of coverage
        topic_percentages = topic_counts.div(
            topic_counts.sum(axis=1),
            axis=0
        ) * 100

        # Calculate changes between periods
        topic_changes = topic_percentages.diff()

        return {
            "counts": topic_counts,
            "percentages": topic_percentages,
            "changes": topic_changes,
            "analyzed_articles": len(data)
        }

    def identify_topic_trends(self, trend_results,
                              growth_threshold=3.0,
                              spike_threshold=20.0):
        """Identify popular, emerging, declining, and spiking topics."""

        percentages = trend_results["percentages"]
        changes = trend_results["changes"]

        if len(percentages) < 2:
            raise ValueError("At least two periods are required.")

        latest_period = percentages.index[-1]

        latest_coverage = percentages.iloc[-1]
        latest_changes = changes.iloc[-1]

        popular_topics = latest_coverage.sort_values(
            ascending=False
        )

        emerging_topics = latest_changes[
            latest_changes >= growth_threshold
        ].sort_values(ascending=False)

        declining_topics = latest_changes[
            latest_changes <= -growth_threshold
        ].sort_values()

        stable_topics = latest_changes[
            latest_changes.abs() < growth_threshold
        ]

        spikes = []

        for period, row in changes.iterrows():

            for topic_id, change in row.items():

                if change >= spike_threshold:

                    spikes.append({
                        "period": str(period),
                        "topic_id": int(topic_id),
                        "change": float(change)
                    })

        return {
            "latest_period": str(latest_period),
            "popular_topics": popular_topics,
            "emerging_topics": emerging_topics,
            "declining_topics": declining_topics,
            "stable_topics": stable_topics,
            "spikes": spikes
        }
