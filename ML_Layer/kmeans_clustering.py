#kmeans_clustering.py
from sklearn.cluster import KMeans
import numpy as np
from ML_Layer.concept_relationships import train_word2vec


def get_concept_vector(model, concept):
    """
    Input: trained Word2Vec model, a concept string (may be multi-word)
    Output: averaged vector for the concept, or None if no words are
    found in the model's vocabulary
    """
    words = [w for w in concept.split() if w in model.wv]
    if not words:
        return None
    vectors = [model.wv[w] for w in words]
    return np.mean(vectors, axis=0)


def cluster_concepts(cleaned_text, concepts_by_section, n_clusters=4):
    """
    Input: cleaned text, dict of {section: [(concept, freq), ...]}
    Output: list of dicts, e.g.
        {"concept": "student data", "cluster": 2}
    Groups all unique concepts into n_clusters groups based on
    Word2Vec vector similarity, using KMeans.
    """
    model = train_word2vec(cleaned_text)

    all_concepts = set()
    for section, concept_list in concepts_by_section.items():
        for concept, freq in concept_list:
            all_concepts.add(concept)

    concept_list = []
    vectors = []
    for concept in all_concepts:
        vec = get_concept_vector(model, concept)
        if vec is not None:
            concept_list.append(concept)
            vectors.append(vec)

    if len(vectors) < n_clusters:
        n_clusters = len(vectors)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors)

    results = []
    for concept, label in zip(concept_list, labels):
        results.append({"concept": concept, "cluster": int(label)})

    return results