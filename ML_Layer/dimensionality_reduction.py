#dimensionality_reduction.py
from sklearn.decomposition import PCA
from ML_Layer.concept_relationships import train_word2vec
from ML_Layer.kmeans_clustering import get_concept_vector


def reduce_concepts_to_2d(cleaned_text, concepts_by_section):
    """
    Input: cleaned text, dict of {section: [(concept, freq), ...]}
    Output: list of dicts, e.g.
        {"concept": "student data", "x": 0.42, "y": -1.13}
    Reduces each concept's Word2Vec vector down to 2D coordinates using
    PCA, so concepts can be plotted on a scatter chart. Concepts that are
    closer together in the plot are more semantically similar.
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

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(vectors)

    results = []
    for concept, (x, y) in zip(concept_list, coords):
        results.append({
            "concept": concept,
            "x": round(float(x), 3),
            "y": round(float(y), 3)
        })

    return results