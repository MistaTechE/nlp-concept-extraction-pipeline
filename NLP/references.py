#references.py
import os
from collections import Counter
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_concepts, strip_citations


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