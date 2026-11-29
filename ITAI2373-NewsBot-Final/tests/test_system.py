
import time
import pandas as pd


class NewsBot2TestSuite:
    """Testing and validation framework for NewsBot 2.0."""

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system
        self.test_results = []

    def run_test(self, name, test_function, group="General"):
        """Execute a test and record its results."""

        start = time.perf_counter()

        try:
            assert test_function(), "Test condition not satisfied."
            status = "PASSED"
            error = ""

        except Exception as e:
            status = "FAILED"
            error = str(e)

        result = {
            "Group": group,
            "Test": name,
            "Status": status,
            "Time (seconds)": round(
                time.perf_counter() - start, 4
            ),
            "Error": error
        }

        self.test_results.append(result)

        return result

    def get_results(self):
        """Return all recorded test results."""

        return pd.DataFrame(self.test_results)

    def reset_results(self):
        """Clear previous test results."""

        self.test_results = []

    def test_individual_components(self):
        """Test individual NewsBot components."""

        group = "Component"

        # Classification
        self.run_test(
            "Article classification",
            lambda: self.newsbot.classify_article(
                "The football team won the championship match."
            )["category"] == "sport",
            group
        )

        # Topic modeling
        self.run_test(
            "Topic discovery",
            lambda: len(self.newsbot.analyze_topics(
                "The football team won the championship match."
            )) > 0,
            group
        )

        # Sentiment analysis
        from src.analysis.sentiment_analyzer import analyze_sentiment

        self.run_test(
            "Positive sentiment",
            lambda: analyze_sentiment(
                "This is excellent and wonderful news!"
            )["sentiment_label"] == "positive",
            group
        )

        self.run_test(
            "Negative sentiment",
            lambda: analyze_sentiment(
                "This is terrible and disappointing news."
            )["sentiment_label"] == "negative",
            group
        )

        # Entity extraction
        from src.analysis.ner_extractor import extract_entities

        self.run_test(
            "Named entity extraction",
            lambda: any(
                entity["text"] == "Microsoft"
                and entity["label"] == "ORG"
                for entity in extract_entities(
                    "Microsoft acquired GitHub."
                )
            ),
            group
        )

        # Summarization
        article = self.newsbot.dataset.iloc[0]["Text"]

        self.run_test(
            "Article summarization",
            lambda: 0 < len(
                self.newsbot.summarize_article(article).split()
            ) < len(article.split()),
            group
        )

        # Language detection
        self.run_test(
            "Language detection",
            lambda: self.newsbot.detect_language(
                "This is an English news article about technology."
            )["language"] == "en",
            group
        )

        # Translation
        self.run_test(
            "English translation bypass",
            lambda: self.newsbot.translate_article(
                article
            )["translated_text"] == article,
            group
        )

        # Semantic search
        self.run_test(
            "Semantic search",
            lambda: len(self.newsbot.search_articles(
                "Technology and artificial intelligence",
                top_k=3
            )) == 3,
            group
        )

        # Response generation
        self.run_test(
            "Conversational response",
            lambda: bool(self.newsbot.chat(
                "Find 3 technology articles"
            ).strip()),
            group
        )

        return self.get_results()

    def test_performance(self, sample_size=10):
        """Measure system processing speed and memory usage."""

        import os
        import psutil

        process = psutil.Process(os.getpid())

        samples = self.newsbot.dataset["Text"].sample(
            n=sample_size,
            random_state=42
        ).tolist()

        memory_before = process.memory_info().rss / (1024 ** 2)

        # Remove selected articles from cache
        for text in samples:
            self.newsbot.analysis_cache.pop(text, None)

        # Uncached processing
        start = time.perf_counter()

        self.newsbot.comprehensive_analysis(samples[0])

        uncached_time = time.perf_counter() - start

        # Cached processing
        start = time.perf_counter()

        self.newsbot.comprehensive_analysis(samples[0])

        cached_time = time.perf_counter() - start

        # Batch processing without cached results
        for text in samples:
            self.newsbot.analysis_cache.pop(text, None)

        batch_results = self.newsbot.batch_analysis(samples)

        batch_time = batch_results["processing_time"]

        memory_after = process.memory_info().rss / (1024 ** 2)

        results = {
            "Uncached processing (seconds)": uncached_time,
            "Cached processing (seconds)": cached_time,
            "Cache speedup (times)": uncached_time / max(cached_time, 1e-9),
            "Batch size": sample_size,
            "Successful articles": batch_results["successful"],
            "Batch processing (seconds)": batch_time,
            "Average time per article (seconds)": batch_time / sample_size,
            "Memory before (MB)": memory_before,
            "Memory after (MB)": memory_after,
            "Memory change (MB)": memory_after - memory_before
        }

        self.run_test(
            "Performance batch completion",
            lambda: batch_results["successful"] == sample_size,
            group="Performance"
        )

        return pd.DataFrame(
            results.items(),
            columns=["Metric", "Value"]
        )

    def test_edge_cases(self):
        """Test system robustness with unusual inputs."""

        group = "Edge Case"

        def rejects_input(value):
            try:
                self.newsbot.comprehensive_analysis(value)
                return False
            except (ValueError, TypeError):
                return True

        # Empty article
        self.run_test(
            "Empty article",
            lambda: rejects_input(""),
            group
        )

        # Whitespace-only article
        self.run_test(
            "Whitespace-only article",
            lambda: rejects_input("   "),
            group
        )

        # Missing input
        self.run_test(
            "Missing article",
            lambda: rejects_input(None),
            group
        )

        # Invalid data type
        self.run_test(
            "Invalid data type",
            lambda: rejects_input(12345),
            group
        )

        # Very short article
        self.run_test(
            "Short article summarization",
            lambda: self.newsbot.summarize_article(
                "Technology is improving."
            ) == "Technology is improving.",
            group
        )

        # Very long article
        long_article = "Technology news. " * 5000

        self.run_test(
            "Long article validation",
            lambda: rejects_input(long_article),
            group
        )

        # Non-English input
        self.run_test(
            "Non-English language detection",
            lambda: self.newsbot.detect_language(
                "La tecnología está cambiando el mundo."
            )["language"] == "es",
            group
        )

        # Unsupported timeframe
        self.run_test(
            "Unsupported timeframe",
            lambda: "dates" in self.newsbot.chat(
                "Show technology news from this week"
            ).lower(),
            group
        )

        # Empty conversation input
        self.run_test(
            "Empty conversation query",
            lambda: bool(self.newsbot.chat("").strip()),
            group
        )

        return self.get_results()
