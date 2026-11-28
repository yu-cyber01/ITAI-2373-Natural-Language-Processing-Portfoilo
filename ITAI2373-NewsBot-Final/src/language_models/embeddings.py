
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class SemanticSearchEngine:
    """Search news articles using semantic similarity."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.articles = None
        self.embeddings = None

    def index_articles(self, articles):
        """Generate embeddings for the news dataset."""

        self.articles = articles.copy().reset_index(drop=True)

        self.embeddings = self.model.encode(
            self.articles["Text"].tolist(),
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        return self.embeddings.shape

    def search(self, query, top_k=5):
        """Return the most semantically relevant articles."""

        if self.embeddings is None:
            raise ValueError("Index articles before searching.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must contain valid text.")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        scores = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        indices = np.argsort(scores)[::-1][:top_k]

        results = self.articles.iloc[indices].copy()
        results["similarity_score"] = scores[indices]

        return results.reset_index(drop=True)
#Add query expansion to embeddings.py
    def expand_query(self, query):
        """Expand a query using related WordNet terms."""

        from nltk.corpus import wordnet
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords

        stop_words = set(stopwords.words("english"))
        expanded_terms = []

        for word in word_tokenize(query.lower()):

            if not word.isalpha() or word in stop_words:
                continue

            synsets = wordnet.synsets(word)

            if synsets:
                synonyms = [
                    lemma.name().replace("_", " ")
                    for lemma in synsets[0].lemmas()
                    if lemma.name().lower() != word
                ]

                expanded_terms.extend(synonyms[:2])

        expanded_terms = list(dict.fromkeys(expanded_terms))

        return " ".join([query] + expanded_terms)
