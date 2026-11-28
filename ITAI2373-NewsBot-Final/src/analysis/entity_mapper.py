
from src.analysis.ner_extractor import nlp


def extract_relationships(text):
    """Extract relationships between named entities."""

    doc = nlp(text)
    relationships = []

    for sentence in doc.sents:

        entities = [
            ent for ent in sentence.ents
            if ent.label_ in [
                "PERSON", "ORG", "GPE",
                "LOC", "EVENT", "PRODUCT"
            ]
        ]

        for verb in sentence:
            if verb.pos_ != "VERB":
                continue

            subjects = [
                child for child in verb.children
                if child.dep_ in ["nsubj", "nsubjpass"]
            ]

            objects = [
                child for child in verb.children
                if child.dep_ in ["dobj", "obj", "attr"]
            ]

            for subject in subjects:
                for obj in objects:

                    source = next(
                        (ent.text for ent in entities
                         if ent.start <= subject.i < ent.end),
                        None
                    )

                    target = next(
                        (ent.text for ent in entities
                         if ent.start <= obj.i < ent.end),
                        None
                    )

                    if source and target:
                        relationships.append({
                            "source": source,
                            "relationship": verb.lemma_,
                            "target": target
                        })

    return relationships
