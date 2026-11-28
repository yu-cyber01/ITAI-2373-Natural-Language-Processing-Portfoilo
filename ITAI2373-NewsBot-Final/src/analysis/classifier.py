import joblib
import numpy as np


class NewsClassifier:
    """Original news classification system."""

    def __init__(self, model_path, vectorizer_path):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, processed_text):
        features = self.vectorizer.transform([processed_text])
        return self.model.predict(features)[0]

    def predict_with_confidence(self, processed_text):
        features = self.vectorizer.transform([processed_text])
        probabilities = self.model.predict_proba(features)[0]

        return {
            "category": self.model.classes_[probabilities.argmax()],
            "confidence": float(probabilities.max())
        }


class AdvancedNewsClassifier(NewsClassifier):
    """Enhanced classification with ranked categories and explanations."""

    def __init__(self, model_path, vectorizer_path,
                 confidence_threshold=0.50):
        super().__init__(model_path, vectorizer_path)
        self.confidence_threshold = confidence_threshold

    def predict_with_confidence(self, processed_text, top_k=3):
        """Return the primary and alternative categories."""

        features = self.vectorizer.transform([processed_text])

        if features.nnz == 0:
            raise ValueError("No recognized words in the article.")

        probabilities = self.model.predict_proba(features)[0]
        ranked_indices = np.argsort(probabilities)[::-1][:top_k]

        ranked_categories = [
            {
                "category": str(self.model.classes_[i]),
                "confidence": float(probabilities[i])
            }
            for i in ranked_indices
        ]

        primary = ranked_categories[0]

        return {
            "category": primary["category"],
            "confidence": primary["confidence"],
            "alternative_categories": ranked_categories[1:],
            "low_confidence": (
                primary["confidence"] < self.confidence_threshold
            ),
            "key_words": self.explain_prediction(processed_text)
        }

    def explain_prediction(self, processed_text, n_words=10):
        """Identify words supporting the predicted category."""

        features = self.vectorizer.transform([processed_text])
        predicted_category = self.model.predict(features)[0]

        class_index = np.where(
            self.model.classes_ == predicted_category
        )[0][0]

        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.model.coef_[class_index]

        contributions = features.toarray()[0] * coefficients

        ranked_indices = np.argsort(contributions)[::-1]

        key_words = [
            str(feature_names[i])
            for i in ranked_indices
            if contributions[i] > 0
        ][:n_words]

        return key_words
