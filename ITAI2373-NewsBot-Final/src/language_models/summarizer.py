# Create summarizer.py

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.analysis.ner_extractor import nlp

class IntelligentSummarizer:
    """Generate extractive summaries of news articles."""

    def summarize(self, article_text, max_sentences=3):
        """Select the most important sentences."""

        if not isinstance(article_text, str) or not article_text.strip():
            raise ValueError("Article must contain valid text.")

        if max_sentences < 1:
            raise ValueError("Select at least one sentence.")

        doc = nlp(article_text)

        sentences = [
            sent.text.strip()
            for sent in doc.sents
            if sent.text.strip()
        ]

        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english")

        try:
            matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            return " ".join(sentences[:max_sentences])

        scores = np.asarray(matrix.sum(axis=1)).ravel()

        selected = np.argsort(scores)[-max_sentences:]
        selected = sorted(selected)

        return " ".join(sentences[i] for i in selected)
