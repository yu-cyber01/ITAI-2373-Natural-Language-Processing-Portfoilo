
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


class NewsBot2Evaluator:
    """Evaluation framework for NewsBot 2.0."""

    def __init__(self, newsbot_system):
        self.newsbot = newsbot_system
        self.evaluation_results = {}

    def record_evaluation(self, component, results):
        """Store evaluation results for a component."""

        self.evaluation_results[component] = results

    def get_results(self):
        """Return all stored evaluation results."""

        return self.evaluation_results

    def evaluate_classification_performance(self, test_data):
        """Evaluate classification performance and confidence."""

        actual = test_data["Category"].tolist()
        predicted = []
        confidences = []

        for text in test_data["Text"]:
            result = self.newsbot.classify_article(text)

            predicted.append(result["category"])
            confidences.append(result["confidence"])

        labels = sorted(set(actual) | set(predicted))

        # Overall classification metrics
        metrics = {
            "accuracy": accuracy_score(actual, predicted),
            "precision": precision_score(
                actual, predicted, average="weighted", zero_division=0
            ),
            "recall": recall_score(
                actual, predicted, average="weighted", zero_division=0
            ),
            "f1_score": f1_score(
                actual, predicted, average="weighted", zero_division=0
            )
        }

        # Per-class performance
        class_report = pd.DataFrame(
            classification_report(
                actual,
                predicted,
                output_dict=True,
                zero_division=0
            )
        ).transpose()

        # Confusion matrix
        matrix = pd.DataFrame(
            confusion_matrix(actual, predicted, labels=labels),
            index=labels,
            columns=labels
        )

        # Confidence calibration
        confidence = np.array(confidences)
        correct = np.array(actual) == np.array(predicted)

        bins = np.linspace(0, 1, 11)
        calibration = []
        ece = 0.0

        for i in range(10):
            mask = (
                (confidence >= bins[i]) &
                (confidence < bins[i + 1])
            )

            if i == 9:
                mask = mask | (confidence == 1.0)

            if mask.sum() > 0:
                avg_confidence = confidence[mask].mean()
                avg_accuracy = correct[mask].mean()

                ece += (
                    mask.mean() *
                    abs(avg_confidence - avg_accuracy)
                )

                calibration.append({
                    "Confidence Range": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                    "Samples": int(mask.sum()),
                    "Mean Confidence": avg_confidence,
                    "Observed Accuracy": avg_accuracy
                })

        metrics["mean_confidence"] = confidence.mean()
        metrics["expected_calibration_error"] = ece

        results = {
            "sample_size": len(test_data),
            "metrics": metrics,
            "classification_report": class_report,
            "confusion_matrix": matrix,
            "calibration": pd.DataFrame(calibration)
        }

        self.record_evaluation("classification", results)

        return results

    def evaluate_topic_modeling_quality(self, documents):
        """Evaluate topic coherence and diversity."""

        from sklearn.feature_extraction.text import CountVectorizer
        from itertools import combinations

        vectorizer = CountVectorizer(
            binary=True,
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(documents)
        vocabulary = vectorizer.vocabulary_
        n_documents = len(documents)

        document_frequency = np.asarray(
            matrix.sum(axis=0)
        ).ravel()

        evaluation = []

        for method in ["lda", "nmf"]:

            engine = self.newsbot.load_topic_engine(method)
            engine = self.newsbot.topic_engine

            words = engine.vectorizer.get_feature_names_out()

            topic_keywords = [
                [words[i] for i in topic.argsort()[-10:][::-1]]
                for topic in engine.model.components_
            ]

            coherence_scores = []

            for keywords in topic_keywords:
                pair_scores = []

                for word1, word2 in combinations(keywords, 2):

                    if word1 not in vocabulary or word2 not in vocabulary:
                        continue

                    i = vocabulary[word1]
                    j = vocabulary[word2]

                    p1 = document_frequency[i] / n_documents
                    p2 = document_frequency[j] / n_documents

                    p12 = (
                        matrix[:, i].multiply(matrix[:, j]).sum()
                        / n_documents
                    )

                    if p12 == 0:
                        pair_scores.append(-1.0)
                    elif p12 == 1:
                        pair_scores.append(0.0)
                    else:
                        npmi = np.log(p12 / (p1 * p2)) / -np.log(p12)
                        pair_scores.append(npmi)

                if pair_scores:
                    coherence_scores.append(np.mean(pair_scores))

            all_keywords = [
                word
                for topic in topic_keywords
                for word in topic
            ]

            diversity = len(set(all_keywords)) / len(all_keywords)

            evaluation.append({
                "Model": method.upper(),
                "Topics": len(topic_keywords),
                "Coherence (NPMI)": np.mean(coherence_scores),
                "Topic Diversity": diversity,
                "Unique Keywords": len(set(all_keywords)),
                "Total Keywords": len(all_keywords)
            })

        results = pd.DataFrame(evaluation)

        self.record_evaluation("topic_modeling", results)

        return results

    def evaluate_summarization_quality(self, articles_and_summaries):
        """Evaluate summary length and quality."""

        evaluation = []

        for article in articles_and_summaries:

            original_words = len(article["original_text"].split())
            summary_words = len(article["summary"].split())

            reduction = (
                1 - summary_words / original_words
            ) * 100 if original_words else 0

            evaluation.append({
                "Category": article["category"],
                "Original Words": original_words,
                "Summary Words": summary_words,
                "Word Reduction (%)": reduction,
                "Faithfulness": article["faithfulness"],
                "Readability": article["readability"],
                "Coverage": article["coverage"]
            })

        results = pd.DataFrame(evaluation)

        results["Overall Quality"] = results[
            ["Faithfulness", "Readability", "Coverage"]
        ].mean(axis=1)

        self.record_evaluation("summarization", results)

        return results

    def evaluate_user_experience(self, user_interactions):
        """Evaluate query understanding and task completion."""

        evaluation = []

        for interaction in user_interactions:

            result = self.newsbot.conversation.classify_intent(
                interaction["query"]
            )

            predicted = result["primary_intent"]
            expected = interaction["expected_intent"]

            evaluation.append({
                "Query": interaction["query"],
                "Expected Intent": expected,
                "Predicted Intent": predicted,
                "Correct": predicted == expected
            })

        details = pd.DataFrame(evaluation)

        results = {
            "total_queries": len(details),
            "correct_predictions": int(details["Correct"].sum()),
            "intent_accuracy": details["Correct"].mean(),
            "query_details": details
        }

        self.record_evaluation("user_experience", results)

        return results

    def generate_evaluation_report(self):
        """Generate a consolidated system evaluation report."""

        classification = self.evaluation_results["classification"]
        topics = self.evaluation_results["topic_modeling"]
        summaries = self.evaluation_results["summarization"]
        ux = self.evaluation_results["user_experience"]

        nmf = topics[topics["Model"] == "NMF"].iloc[0]

        report = [
            ["Classification", "Accuracy",
             classification["metrics"]["accuracy"] * 100, "%"],

            ["Classification", "Weighted F1-score",
             classification["metrics"]["f1_score"] * 100, "%"],

            ["Classification", "Calibration Error",
             classification["metrics"]["expected_calibration_error"] * 100, "%"],

            ["Topic Modeling", "NMF Coherence",
             nmf["Coherence (NPMI)"], "NPMI"],

            ["Topic Modeling", "NMF Diversity",
             nmf["Topic Diversity"] * 100, "%"],

            ["Topic Modeling", "NMF Category Alignment",
             nmf["Category Alignment"] * 100, "%"],

            ["Summarization", "Average Word Reduction",
             summaries["Word Reduction (%)"].mean(), "%"],

            ["Summarization", "Overall Quality",
             summaries["Overall Quality"].mean(), "/5"],

            ["Conversation", "Intent Accuracy",
             ux["intent_accuracy"] * 100, "%"],

            ["Conversation", "Functional Test Completion",
             ux["task_completion_rate"] * 100, "%"],

            ["Semantic Search", "Category Precision@5",
             ux["search_category_precision_at_5"] * 100, "%"]
        ]

        return pd.DataFrame(
            report,
            columns=["Component", "Metric", "Score", "Unit"]
        )
