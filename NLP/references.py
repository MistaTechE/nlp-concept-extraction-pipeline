#references.py
import os
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_concepts, strip_citations


def process_references(references_dir="input/references"):
    """
    Input: path to folder containing reference PDFs
    Output: list of (concept, frequency) tuples, most significant first
    Extracts and cleans every PDF in the folder, combines all text
    together, strips citations, then extracts concepts from the
    combined text as a whole (no section-splitting, since references
    don't follow the assignment's section structure).
    """
    combined_text = ""

    for filename in os.listdir(references_dir):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(references_dir, filename)
            raw_text = extract_pdf(file_path)
            cleaned = clean_text(raw_text)
            combined_text += cleaned + " "

    combined_text = strip_citations(combined_text)
    concepts = extract_concepts(combined_text, top_n=20)

    return concepts