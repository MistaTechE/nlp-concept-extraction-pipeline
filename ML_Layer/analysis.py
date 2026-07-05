#analysis.py
from sklearn.feature_extraction.text import TfidfVectorizer


def tfidf_scores(sections: dict, top_n: int = 8) -> dict:
    """
    Input: dict of {section_name: section_text}
    Output: dict of {section_name: [(word, score), ...]}
    Scores words by how distinctive they are to each section compared
    to the paper as a whole, using TF-IDF. Higher score = more unique
    to that section, not just frequent overall.
    """
    section_names = list(sections.keys())
    documents = [sections[name] for name in section_names]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    results = {}
    for i, section_name in enumerate(section_names):
        row = tfidf_matrix[i].toarray()[0]
        scored_words = list(zip(feature_names, row))
        scored_words.sort(key=lambda x: x[1], reverse=True)
        results[section_name] = [
            (word, round(float(score), 3))
            for word, score in scored_words[:top_n]
            if score > 0
        ]
    return results