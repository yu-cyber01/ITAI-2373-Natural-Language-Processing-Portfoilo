
import re
from src.analysis.ner_extractor import extract_entities

class QueryProcessor:
    """Extract parameters from natural language news queries."""

    def __init__(self):
        self.categories = {
            "tech": ["tech", "technology"],
            "business": ["business", "finance", "economy"],
            "politics": ["politics", "political"],
            "sport": ["sport", "sports"],
            "entertainment": ["entertainment"]
        }

        self.sentiments = ["positive", "negative", "neutral"]

        self.timeframes = [
            "today", "yesterday",
            "this week", "last week",
            "this month", "last month",
            "this year", "last year"
        ]

    def extract_query_entities(self, user_query):
        """Extract categories, sentiment, entities and filters."""

        query = user_query.lower()

        parameters = {
            "categories": [],
            "sentiment": None,
            "timeframe": None,
            "companies": [],
            "people": [],
            "locations": [],
            "limit": None
        }

        # Extract news categories
        for category, keywords in self.categories.items():
            if any(
                re.search(r"\b" + re.escape(word) + r"\b", query)
                for word in keywords
            ):
                parameters["categories"].append(category)

        # Extract sentiment
        for sentiment in self.sentiments:
            if re.search(r"\b" + sentiment + r"\b", query):
                parameters["sentiment"] = sentiment
                break

        # Extract timeframe
        for timeframe in self.timeframes:
            if timeframe in query:
                parameters["timeframe"] = timeframe
                break

        # Extract requested number of articles
        limit = re.search(
            r"\b(\d+)\s+(?:\w+\s+){0,3}articles?\b",
            query
        )

        if limit:
            parameters["limit"] = int(limit.group(1))

        # Reuse existing named entity recognition
        entities = extract_entities(user_query)

        for entity in entities:
            if entity["label"] == "ORG":

                # Remove command words incorrectly included by NER
                company = re.sub(
                    r"^(compare|find|show|analyze|summarize|explain|search|list)\s+",
                    "",
                    entity["text"],
                    flags=re.IGNORECASE
                ).strip()

                if company:
                    parameters["companies"].append(company)

            elif entity["label"] == "PERSON":
                parameters["people"].append(entity["text"])

            elif entity["label"] in ["GPE", "LOC"]:
                parameters["locations"].append(entity["text"])

        return parameters


from src.conversation.intent_classifier import IntentClassifier
from src.analysis.sentiment_analyzer import analyze_sentiment


class ConversationalInterface:
    """Connect natural language queries to NewsBot capabilities."""

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system
        self.intent_classifier = IntentClassifier()
        self.query_processor = QueryProcessor()
        self.conversation_history = []

    def classify_intent(self, user_query):
        return self.intent_classifier.classify_intent(user_query)

    def extract_query_entities(self, user_query):
        return self.query_processor.extract_query_entities(user_query)

    def retrieve_articles(self, user_query, entities):
        """Retrieve articles using semantic search and filters."""

        if self.newsbot.dataset is None:
            self.newsbot.load_dataset()

        candidates = self.newsbot.dataset.copy()

        # Filter by category
        if entities["categories"]:
            candidates = candidates[
                candidates["Category"].isin(entities["categories"])
            ]

        # Filter by named entities
        names = (
            entities["companies"]
            + entities["people"]
            + entities["locations"]
        )

        if names:
            pattern = "|".join(
                r"\b" + re.escape(name) + r"\b"
                for name in names
            )

            candidates = candidates[
                candidates["Text"].str.contains(
                    pattern, case=False, na=False, regex=True
                )
            ]

        # Filter by sentiment
        if entities["sentiment"] and not candidates.empty:
            candidates = candidates.copy()

            candidates["sentiment"] = candidates["Text"].apply(
                lambda text: analyze_sentiment(text)["sentiment_label"]
            )

            candidates = candidates[
                candidates["sentiment"] == entities["sentiment"]
            ]

        if candidates.empty:
            return candidates

        # Rank matching articles using semantic search
        ranked = self.newsbot.search_articles(
            user_query,
            top_k=len(self.newsbot.dataset)
        )

        ranked = ranked[
            ranked["ArticleId"].isin(candidates["ArticleId"])
            & (ranked["similarity_score"] >= 0.20)
        ]

        limit = entities["limit"]

        if limit is None:
            limit = self.newsbot.config.max_search_results

        limit = max(1, min(limit, 20))

        return ranked.head(limit).reset_index(drop=True)

    def process_query(self, user_query):
        """Understand and execute a natural language query."""

        intent_result = self.classify_intent(user_query)
        entities = self.extract_query_entities(user_query)

        intents = intent_result["detected_intents"]

        results = {
            "query": user_query,
            "intent": intent_result["primary_intent"],
            "entities": entities,
            "results": {},
            "message": None
        }

        if not intents:
            results["message"] = (
                "Please enter a news-related search or analysis request."
            )
            return results

        # Real publication dates are unavailable
        if entities["timeframe"]:
            results["message"] = (
                "Publication dates are unavailable in the BBC dataset. "
                "Please search without a timeframe."
            )
            return results

        # Reject common unsupported location-service requests
        if re.search(
            r"\b(nearest|near me|nearby|directions)\b",
            user_query.lower()
        ):
            results["message"] = (
                "NewsBot searches news articles, not local services."
            )
            return results

        articles = self.retrieve_articles(user_query, entities)

        if articles.empty:
            results["message"] = "No matching articles found."
            return results

        results["articles"] = articles

        for intent in intents:

            if intent == "search":
                results["results"]["search"] = articles[
                    ["ArticleId", "Category", "similarity_score"]
                ].to_dict("records")

            elif intent == "summarize":
                results["results"]["summarize"] = [
                    {
                        "ArticleId": row["ArticleId"],
                        "summary": self.newsbot.summarize_article(
                            row["Text"]
                        )
                    }
                    for _, row in articles.iterrows()
                ]

            elif intent == "analyze":
                results["results"]["analyze"] = [
                    {
                        "ArticleId": row["ArticleId"],
                        "analysis": self.newsbot.analyze_article(
                            row["Text"],
                            analyses=[
                                "classification",
                                "sentiment",
                                "topics"
                            ]
                        )
                    }
                    for _, row in articles.iterrows()
                ]

            elif intent == "compare":
                groups = (
                    entities["companies"]
                    or entities["people"]
                    or entities["categories"]
                )

                comparison = []

                for group in groups:
                    if group in self.query_processor.categories:
                        matching = self.newsbot.dataset[
                            self.newsbot.dataset["Category"] == group
                        ]
                    else:
                        matching = self.newsbot.dataset[
                            self.newsbot.dataset["Text"].str.contains(
                                r"\b" + re.escape(group) + r"\b",
                                case=False,
                                na=False,
                                regex=True
                            )
                        ]

                    scores = matching["Text"].apply(
                        lambda text: analyze_sentiment(text)["compound"]
                    )

                    comparison.append({
                        "group": group,
                        "article_count": len(matching),
                        "average_sentiment": (
                            round(float(scores.mean()), 4)
                            if not matching.empty else None
                        )
                    })

                results["results"]["compare"] = comparison

            elif intent == "explain":
                results["results"]["explain"] = [
                    {
                        "ArticleId": row["ArticleId"],
                        "relationships": self.newsbot.analyze_article(
                            row["Text"],
                            analyses=["relationships"]
                        )["relationships"]
                    }
                    for _, row in articles.iterrows()
                ]

        self.conversation_history.append(results)

        return results


class ContextualConversationalInterface(ConversationalInterface):
    """Support follow-up queries using conversation history."""

    def __init__(self, newsbot_system):
        super().__init__(newsbot_system)
        self.last_result = None

    def process_query(self, user_query):

        query = user_query.lower().strip()

        # Handle requests for top articles from previous results
        top_match = re.search(r"\btop\s+(\d+)\b", query)

        if top_match:

            if self.last_result is None:
                return {
                    "query": user_query,
                    "results": {},
                    "message": "Please search for articles first."
                }

            limit = max(1, min(int(top_match.group(1)), 20))

            articles = self.last_result["articles"].head(limit).copy()
            articles = articles.reset_index(drop=True)

            results = {
                "query": user_query,
                "intent": "search",
                "entities": self.last_result["entities"].copy(),
                "articles": articles,
                "results": {
                    "search": articles[
                        ["ArticleId", "Category", "similarity_score"]
                    ].to_dict("records")
                },
                "message": None
            }

            results["entities"]["limit"] = len(articles)

            self.conversation_history.append(results)
            self.last_result = results

            return results

        # Detect references to previous articles
        is_follow_up = bool(re.search(
            r"\b(them|their|those|these|previous|same|it)\b",
            query
        ))

        if is_follow_up:

            if self.last_result is None:
                return {
                    "query": user_query,
                    "results": {},
                    "message": "Please search for articles first."
                }

            articles = self.last_result["articles"]
            entities = self.last_result["entities"]

            intent_result = self.classify_intent(user_query)
            intent = intent_result["primary_intent"]

            results = {
                "query": user_query,
                "intent": intent,
                "entities": entities,
                "articles": articles,
                "results": {},
                "message": None
            }

            # Summarize previously retrieved articles
            if intent == "summarize":
                results["results"]["summarize"] = [
                    {
                        "ArticleId": row["ArticleId"],
                        "summary": self.newsbot.summarize_article(
                            row["Text"]
                        )
                    }
                    for _, row in articles.iterrows()
                ]

            # Analyze previously retrieved articles
            elif intent == "analyze":
                results["results"]["analyze"] = [
                    {
                        "ArticleId": row["ArticleId"],
                        "analysis": self.newsbot.analyze_article(
                            row["Text"],
                            analyses=[
                                "classification",
                                "sentiment",
                                "topics"
                            ]
                        )
                    }
                    for _, row in articles.iterrows()
                ]

            else:
                results["message"] = (
                    "You can summarize or analyze "
                    "the previously retrieved articles."
                )
                return results

            self.conversation_history.append(results)
            self.last_result = results

            return results

        # Process a new independent query
        results = super().process_query(user_query)

        if not results.get("message") and "articles" in results:
            self.last_result = results

        return results

    def reset_conversation(self):
        """Clear conversation history and context."""

        self.conversation_history.clear()
        self.last_result = None
