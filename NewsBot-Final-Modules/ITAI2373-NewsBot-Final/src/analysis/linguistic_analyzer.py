
import pandas as pd
import spacy

from collections import Counter
from nltk import pos_tag
from nltk.tokenize import word_tokenize

# Initialize spaCy language model
nlp = spacy.load("en_core_web_sm")


def analyze_pos_patterns(text):
    """Analyze part-of-speech patterns in text."""

    if pd.isna(text) or not text:
        return {}

    # Tokenize and tag
    tokens = word_tokenize(str(text))
    pos_tags = pos_tag(tokens)

    # Count POS categories
    pos_counts = Counter([tag for word, tag in pos_tags])
    total_words = len(pos_tags)

    if total_words == 0:
        return {}

    # Convert to proportions
    pos_proportions = {
        pos: count / total_words
        for pos, count in pos_counts.items()
    }

    return pos_proportions


def extract_syntactic_features(text):
    """Extract syntactic features using spaCy dependency parsing."""

    if pd.isna(text) or not text:
        return {}

    # Process text with spaCy
    doc = nlp(str(text))

    features = {
        'num_sentences': len(list(doc.sents)),
        'num_tokens': len(doc),
        'dependency_relations': [],
        'noun_phrases': [],
        'verb_phrases': [],
        'subjects': [],
        'objects': []
    }

    # Extract dependency relations
    for token in doc:
        if not token.is_space and not token.is_punct:
            features['dependency_relations'].append(token.dep_)

    # Extract noun phrases
    for chunk in doc.noun_chunks:
        features['noun_phrases'].append(chunk.text.lower())

    # Extract subjects and objects
    for token in doc:
        if token.dep_ in ['nsubj', 'nsubjpass']:
            features['subjects'].append(token.text.lower())

        elif token.dep_ in ['dobj', 'iobj', 'pobj']:
            features['objects'].append(token.text.lower())

    # Count dependency types
    dep_counts = Counter(features['dependency_relations'])
    features['dependency_counts'] = dict(dep_counts)

    return features


def extract_action_patterns(text):
    """Extract subject-verb-object patterns from text."""

    if pd.isna(text) or not text:
        return []

    doc = nlp(str(text))
    patterns = []

    for token in doc:

        # Find verbs
        if token.pos_ == 'VERB':

            # Find subjects connected to the verb
            subjects = [
                child.text for child in token.children
                if child.dep_ in ['nsubj', 'nsubjpass']
            ]

            # Find objects connected to the verb
            objects = [
                child.text for child in token.children
                if child.dep_ in ['dobj', 'obj', 'iobj']
            ]

            # Save subject-verb-object patterns
            for subject in subjects:
                for obj in objects:
                    patterns.append((subject, token.text, obj))

    return patterns
