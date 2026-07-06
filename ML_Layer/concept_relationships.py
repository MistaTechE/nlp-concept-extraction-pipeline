#concept_relationships.py
import re
from itertools import combinations
from gensim.models import Word2Vec


def train_word2vec(cleaned_text, vector_size=50, window=5, min_count=1):
    """
    Input: cleaned text (single string)
    Output: trained gensim Word2Vec model
    Splits text into pseudo-sentences (on ./!/?) and tokenizes on
    whitespace for training.
    """
    sentences = re.split(r"[.!?]", cleaned_text)
    tokenized = [s.split() for s in sentences if s.strip()]
    model = Word2Vec(
        sentences=tokenized,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=1,
    )
    return model


def concept_similarity(model, concept_a, concept_b):
    """
    Input: trained Word2Vec model, two concept strings (may be multi-word)
    Output: similarity score (float) between the two concepts, or None if
    none of the words in either concept exist in the model's vocabulary
    """
    words_a = [w for w in concept_a.split() if w in model.wv]
    words_b = [w for w in concept_b.split() if w in model.wv]
    if not words_a or not words_b:
        return None
    return model.wv.n_similarity(words_a, words_b)


def build_concept_relationships(cleaned_text, concepts_by_section, top_n=10):
    """
    Input: cleaned text, dict of {section: [(concept, freq), ...]}
    Output: list of relationship dicts, e.g.
        {"source": "student data", "target": "ferpa", "similarity": 0.82}
    Compares every unique concept against every other unique concept
    across all sections and returns the strongest relationships.
    """
    model = train_word2vec(cleaned_text)

    all_concepts = set()
    for section, concept_list in concepts_by_section.items():
        for concept, freq in concept_list:
            all_concepts.add(concept)

    relationships = []
    for concept_a, concept_b in combinations(all_concepts, 2):
        sim = concept_similarity(model, concept_a, concept_b)
        if sim is not None:
            relationships.append({
                "source": concept_a,
                "target": concept_b,
                "similarity": round(float(sim), 3)
            })

    relationships.sort(key=lambda x: x["similarity"], reverse=True)
    return relationships[:top_n], model