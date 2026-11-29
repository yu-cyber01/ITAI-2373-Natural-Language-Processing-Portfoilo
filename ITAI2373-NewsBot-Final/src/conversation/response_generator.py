
class ResponseGenerator:
    """Generate readable responses from NewsBot query results."""

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system

    def generate_response(self, query_results):

        if query_results.get("message"):
            return query_results["message"]

        responses = []
        results = query_results["results"]

        for intent, data in results.items():

            if intent == "search":
                responses.append(
                    f"I found {len(data)} matching articles:"
                )

                articles = query_results["articles"]

                for i, row in articles.iterrows():
                    preview = " ".join(
                        row["Text"].split()[:40]
                    )

                    responses.append(
                        f"\n{i + 1}. Article {row['ArticleId']}\n"
                        f"Category: {row['Category']}\n"
                        f"Similarity: {row['similarity_score']:.2f}\n"
                        f"Preview: {preview}..."
                    )

            elif intent == "summarize":
                responses.append("\nArticle summaries:")

                for item in data:
                    responses.append(
                        f"\nArticle {item['ArticleId']}:\n"
                        f"{item['summary']}"
                    )

            elif intent == "analyze":
                responses.append("\nArticle analysis:")

                for item in data:
                    analysis = item["analysis"]

                    classification = analysis["classification"]
                    sentiment = analysis["sentiment"]
                    topics = analysis["topics"]

                    topic = (
                        topics[0]["topic_name"]
                        if isinstance(topics, list) and topics
                        else "Unavailable"
                    )

                    responses.append(
                        f"\nArticle {item['ArticleId']}\n"
                        f"Category: {classification.get('category', 'Unavailable')}\n"
                        f"Confidence: {classification.get('confidence', 0):.2%}\n"
                        f"Sentiment: {sentiment.get('sentiment_label', 'Unavailable')}\n"
                        f"Main topic: {topic}"
                    )

            elif intent == "compare":
                responses.append("\nCoverage comparison:")

                for item in data:
                    score = item["average_sentiment"]

                    sentiment = (
                        f"{score:.4f}"
                        if score is not None
                        else "Unavailable"
                    )

                    responses.append(
                        f"\n{item['group']}\n"
                        f"Article count: {item['article_count']}\n"
                        f"Average sentiment: {sentiment}"
                    )

            elif intent == "explain":
                responses.append("\nEntity relationships:")

                for item in data:
                    responses.append(
                        f"\nArticle {item['ArticleId']}:"
                    )

                    relationships = item["relationships"]

                    if not isinstance(relationships, list) or not relationships:
                        responses.append(
                            "No relationships could be extracted."
                        )
                        continue

                    for relation in relationships:
                        responses.append(
                            f"- {relation['source']} "
                            f"→ {relation['relationship']} "
                            f"→ {relation['target']}"
                        )

        return "\n".join(responses)
