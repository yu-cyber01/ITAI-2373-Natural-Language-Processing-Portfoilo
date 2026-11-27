import joblib

class NewsClassifier:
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
