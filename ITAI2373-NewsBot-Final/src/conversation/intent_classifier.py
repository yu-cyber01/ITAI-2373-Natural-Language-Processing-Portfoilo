
import re

class IntentClassifier:
    """Identify user intentions from natural language queries."""

    def __init__(self):
        self.intent_keywords = {
            "search": [
                "search", "find", "show", "list", "retrieve"
            ],
            "summarize": [
                "summarize", "summary", "overview", "brief"
            ],
            "analyze": [
                "analyze", "sentiment", "trend", "trends",
                "classify", "classification"
            ],
            "compare": [
                "compare", "difference", "versus", "vs"
            ],
            "explain": [
                "explain", "relationship", "relationships",
                "connection", "connections"
            ]
        }

    def classify_intent(self, user_query):
        """Identify primary and additional intents."""

        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("Query must not be empty.")

        query = user_query.lower()
        scores = {}

        for intent, keywords in self.intent_keywords.items():
            scores[intent] = sum(
                bool(re.search(r"\b" + re.escape(word) + r"\b", query))
                for word in keywords
            )

        matched_intents = [
            intent for intent, score in scores.items()
            if score > 0
        ]

        matched_intents.sort(
            key=lambda intent: scores[intent],
            reverse=True
        )

        return {
            "primary_intent": (
                matched_intents[0] if matched_intents else "unknown"
            ),
            "detected_intents": matched_intents,
            "intent_scores": scores
        }
