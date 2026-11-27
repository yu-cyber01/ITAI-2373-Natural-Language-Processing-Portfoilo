
import pandas as pd
import spacy

# Initialize spaCy language model
nlp = spacy.load("en_core_web_sm")


def extract_entities(text):
    """Extract named entities using spaCy."""

    if pd.isna(text) or not text:
        return []

    # Process text
    doc = nlp(str(text))

    # Extract named entities
    entities = []

    for ent in doc.ents:
        entities.append({
            'text': ent.text,
            'label': ent.label_,
            'start': ent.start_char,
            'end': ent.end_char,
            'description': spacy.explain(ent.label_)
        })

    return entities
