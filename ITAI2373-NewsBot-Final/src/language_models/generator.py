# Content enhancement module

class ContentEnhancer:
    """Enhance news articles with related content."""

    def __init__(self, search_engine, summarizer):
        self.search_engine = search_engine
        self.summarizer = summarizer

    def enhance_article(self, article_text, top_k=3):
        """Generate a summary and recommend related articles."""

        summary = self.summarizer.summarize(article_text)

        related = self.search_engine.search(
            article_text,
            top_k=top_k + 1
        )

        # Exclude the original article
        related = related[
            related["Text"] != article_text
        ].head(top_k)

        return {
            "summary": summary,
            "related_articles": related[
                ["ArticleId", "Category", "Text", "similarity_score"]
            ].to_dict("records")
        }
