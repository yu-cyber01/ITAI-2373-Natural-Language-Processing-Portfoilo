
from src.newsbot_system import NewsBot2System


class NewsBot2IntegratedSystem(NewsBot2System):
    """
    Complete NewsBot 2.0 system with integrated
    analysis, language, multilingual, and conversational modules.
    """

    def __init__(self, config):
        super().__init__(config)

        # System state
        self.analysis_history = []
        self.analysis_cache = {}

        # Load the news dataset
        self.load_dataset()

    def comprehensive_analysis(self, article_text):
        """Perform comprehensive analysis of a single article."""

        from copy import deepcopy

        # Validate input
        if not isinstance(article_text, str) or not article_text.strip():
            raise ValueError("Article text must not be empty.")

        # Check cache
        if article_text in self.analysis_cache:
            return deepcopy(self.analysis_cache[article_text])

        # Detect language
        language = self.detect_language(article_text)

        # Translate non-English articles
        translation = self.translate_article(article_text)
        analysis_text = translation["translated_text"]

        # Run integrated analysis
        results = self.analyze_article(
            analysis_text,
            analyses=[
                "classification",
                "sentiment",
                "entities",
                "relationships",
                "topics",
                "summary",
                "enhancement"
            ]
        )

        analysis_results = {
            "language": language,
            "translation": translation,
            "classification": results["classification"],
            "sentiment": results["sentiment"],
            "entities": results["entities"],
            "relationships": results["relationships"],
            "topics": results["topics"],
            "summary": results["summary"],
            "enhancements": results["enhancement"]
        }

        # Store results
        self.analysis_cache[article_text] = deepcopy(analysis_results)

        self.analysis_history.append({
            "language": language["language"],
            "category": results["classification"].get("category"),
            "word_count": len(article_text.split())
        })

        return analysis_results

    def batch_analysis(self, articles):
        """Analyze multiple articles with progress and error handling."""

        import time

        results = []
        total = len(articles)
        start_time = time.perf_counter()

        for index, article in enumerate(articles, start=1):

            print(f"Processing article {index}/{total}...")

            try:
                analysis = self.comprehensive_analysis(article)

                failed_modules = [
                    name for name, result in analysis.items()
                    if result is None or (
                        isinstance(result, dict) and "error" in result
                    )
                ]

                results.append({
                    "article_number": index,
                    "status": "partial" if failed_modules else "success",
                    "analysis": analysis,
                    "failed_modules": failed_modules
                })

            except Exception as error:
                results.append({
                    "article_number": index,
                    "status": "failed",
                    "error": str(error)
                })

        elapsed_time = time.perf_counter() - start_time

        return {
            "total_articles": total,
            "successful": sum(
                r["status"] == "success" for r in results
            ),
            "partial": sum(
                r["status"] == "partial" for r in results
            ),
            "failed": sum(
                r["status"] == "failed" for r in results
            ),
            "processing_time": elapsed_time,
            "results": results
        }

    def query_interface(self, user_query):
        """Handle natural language queries through the integrated system."""

        return self.chat(user_query)

    def generate_insights_report(self, articles,
                                 report_type="comprehensive"):
        """Generate insights using existing analysis components."""

        from collections import Counter

        valid_types = [
            "summary", "comprehensive",
            "trends", "comparative"
        ]

        if report_type not in valid_types:
            raise ValueError("Invalid report type.")

        # Temporal trends report
        if report_type == "trends":
            return {
                "report_type": report_type,
                "topic_trends": self.analyze_topic_trends(articles),
                "sentiment_trends": self.analyze_sentiment_trends(articles)
            }

        # Cross-language comparative report
        if report_type == "comparative":
            return {
                "report_type": report_type,
                "comparison": self.compare_articles(articles)
            }

        # Summary and comprehensive reports
        batch = self.batch_analysis(articles)

        categories = Counter()
        sentiments = Counter()
        languages = Counter()

        for item in batch["results"]:
            if item["status"] == "failed":
                continue

            analysis = item["analysis"]

            categories[
                analysis["classification"].get("category", "unknown")
            ] += 1

            sentiments[
                analysis["sentiment"].get("sentiment_label", "unknown")
            ] += 1

            languages[
                analysis["language"].get("language", "unknown")
            ] += 1

        report = {
            "report_type": report_type,
            "total_articles": batch["total_articles"],
            "successful": batch["successful"],
            "partial": batch["partial"],
            "failed": batch["failed"],
            "category_distribution": dict(categories),
            "sentiment_distribution": dict(sentiments),
            "language_distribution": dict(languages),
            "processing_time": batch["processing_time"]
        }

        if report_type == "comprehensive":
            report["article_details"] = batch["results"]

        return report
