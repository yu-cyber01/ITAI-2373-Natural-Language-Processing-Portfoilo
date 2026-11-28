from src.analysis.ner_extractor import extract_entities


class CulturalContextAnalyzer:
    """Identify regional and contextual references in news articles."""

    def extract_cultural_context(self, text, source_language, region):
        entities = extract_entities(text)

        def get_entities(labels):
            return list(dict.fromkeys(
                entity["text"]
                for entity in entities
                if entity["label"] in labels
            ))

        return {
            "source_language": source_language,
            "source_region": region,
            "geographic_references": get_entities(["GPE", "LOC"]),
            "organizations": get_entities(["ORG"]),
            "people": get_entities(["PERSON"]),
            "nationality_and_groups": get_entities(["NORP"]),
            "facilities": get_entities(["FAC"]),
            "historical_and_time_references": get_entities(
                ["DATE", "TIME", "EVENT"]
            )
        }
