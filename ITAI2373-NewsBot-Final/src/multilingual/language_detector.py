from langdetect import detect_langs, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 42


class LanguageDetector:
    """Detect article language with confidence scoring."""

    def __init__(self, confidence_threshold=0.80):
        self.confidence_threshold = confidence_threshold

    def detect_language(self, text):
        """Identify the most likely language."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must not be empty.")

        try:
            predictions = detect_langs(text)
            best = predictions[0]

            return {
                "language": best.lang,
                "confidence": round(best.prob, 4),
                "low_confidence": (
                    best.prob < self.confidence_threshold
                ),
                "alternative_languages": [
                    {
                        "language": prediction.lang,
                        "confidence": round(prediction.prob, 4)
                    }
                    for prediction in predictions[1:]
                ]
            }

        except LangDetectException:
            return {
                "language": "unknown",
                "confidence": 0.0,
                "low_confidence": True,
                "alternative_languages": []
            }
