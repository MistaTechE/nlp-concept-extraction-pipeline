#references.py
import os
from collections import Counter
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_concepts, strip_citations, nlp, EXTRA_STOPWORDS

def process_references(references_dir="input/references", min_freq=1):
    """
    Input: path to folder containing reference PDFs
    Output: list of (concept, total_frequency) tuples, most frequent first
    Extracts and cleans each PDF individually, extracts concepts from
    each one separately (to avoid spaCy's text length limit), then
    combines the concept counts across all references.
    """
    combined_counts = Counter()

    for filename in os.listdir(references_dir):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(references_dir, filename)
            raw_text = extract_pdf(file_path)
            cleaned = clean_text(raw_text)
            cleaned = strip_citations(cleaned)

            concepts = extract_concepts(cleaned, top_n=None)
            combined_counts.update(dict(concepts))

    filtered = [(concept, freq) for concept, freq in combined_counts.most_common() if freq >= min_freq]
    return filtered


def concepts_near_keyword(text, keyword, window=50, top_n=15):
    """
    Input: full text, a keyword to search for (e.g. "safety"),
    window size (number of words to look before/after each occurrence)
    Output: list of (concept, frequency) tuples for words found near
    the keyword across all its occurrences in the text
    """
    words = text.split()
    nearby_words = []

    for i, word in enumerate(words):
        if word == keyword:
            start = max(0, i - window)
            end = min(len(words), i + window + 1)
            context = words[start:i] + words[i+1:end]
            nearby_words.extend(context)

    doc = nlp(" ".join(nearby_words))
    candidates = []
    for chunk in doc.noun_chunks:
        cleaned = chunk.text.strip().lower()
        words_in_chunk = [w for w in cleaned.split() if w not in EXTRA_STOPWORDS]
        cleaned = " ".join(words_in_chunk)
        if len(cleaned) > 2 and not nlp.vocab[cleaned].is_stop:
            candidates.append(cleaned)

    counts = Counter(candidates)
    return counts.most_common(top_n)


def process_references_by_keyword(references_dir="input/references", keywords=("safety", "legal", "ethical"), window=50):
    """
    Input: path to folder containing reference PDFs, keywords to search
    around, window size
    Output: dict of {keyword: [(concept, freq), ...]}
    Combines all reference text, then finds concepts appearing near
    each keyword across the combined text.
    """
    combined_text = ""
    for filename in os.listdir(references_dir):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(references_dir, filename)
            raw_text = extract_pdf(file_path)
            cleaned = clean_text(raw_text)
            cleaned = strip_citations(cleaned)
            combined_text += cleaned + " "

    results = {}
    for keyword in keywords:
        results[keyword] = concepts_near_keyword(combined_text, keyword, window=window)
    return results