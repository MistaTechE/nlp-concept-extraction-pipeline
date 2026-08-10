#concept_extraction.py
import spacy
from collections import Counter
import re

# Load once at module level so the model isn't reloaded on every call
nlp = spacy.load("en_core_web_sm")

# Keywords used to automatically detect where each section starts in the
# cleaned text. These map directly to the assignment structure:
# safety issue -> legal issue -> ethical issue -> recommendation
SECTION_KEYWORDS = {
    "safety": ["safety issue", "potential safety"],
    "legal": ["legal issue", "potential legal"],
    "ethical": ["ethical issue", "potential ethical"],
    "recommendation": ["recommend", "based on your analysis", "rationale"],
}

# Generic words that survive stopword filtering but aren't useful concepts
EXTRA_STOPWORDS = {
    "issue", "issues", "implication", "implications", "impact", "impacts",
    "technology", "type", "part", "analysis", "example", "examples", "potential", "one", "two",
    "arxiv",
}

def strip_citations(text: str) -> str:
    """
    Input: cleaned text
    Output: text with in-text citations removed
    Removes common APA-style citation patterns like (Author, 2026),
    (Author et al., 2026), (Author, Author, & Author, 2026), and n.d.
    so they don't get picked up as false 'concepts'.
    """
    # Remove parenthetical citations: (Smith, 2026), (Smith et al., 2026), etc.
    text = re.sub(r"\([^()]*\d{4}[^()]*\)", "", text)
    # Remove stray "et al." and "n.d." outside parentheses too
    text = re.sub(r"\bet al\.?\b", "", text)
    text = re.sub(r"n\.d\.", "", text)
    return text

def split_into_sections(text: str) -> dict:
    """
    Input: cleaned text (lowercase, single-line)
    Output: dict mapping section name -> section text
    Splits the paper automatically by locating the first occurrence of each
    section's keywords, in order. Each section runs until the next
    detected section begins.
    """
    # Cut off references/bibliography before splitting into sections
    ref_idx = text.find("references")
    if ref_idx != -1:
        text = text[:ref_idx]

    # Find the earliest matching index for each section
    markers = []
    for section, keywords in SECTION_KEYWORDS.items():
        earliest = None
        for kw in keywords:
            idx = text.find(kw)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            markers.append((earliest, section))

    # Order sections by where they actually appear in the text
    markers.sort(key=lambda x: x[0])

    sections = {}
    for i, (start_idx, section) in enumerate(markers):
        end_idx = markers[i + 1][0] if i + 1 < len(markers) else len(text)
        sections[section] = text[start_idx:end_idx].strip()

    return sections


def extract_concepts(section_text: str, top_n: int = 8) -> list:
    """
    Input: text for a single section
    Output: list of (concept, frequency) tuples, most significant first
    Uses spaCy named entities + noun chunks as candidate concepts,
    filters out stopwords/short junk, and ranks by frequency.
    """
    if not section_text:
        return []

    doc = nlp(section_text)
    candidates = []

    # Named entities (e.g., organizations, laws, product names if present)
    USEFUL_ENT_TYPES = {"ORG", "LAW", "GPE", "NORP", "PRODUCT", "EVENT"}
    for ent in doc.ents:
        if ent.label_ in USEFUL_ENT_TYPES:
            cleaned = ent.text.strip().lower()
            if len(cleaned) > 2:
                candidates.append(cleaned)

    # Noun chunks (e.g., "student data privacy", "ai chatbots")
    for chunk in doc.noun_chunks:
        cleaned = chunk.text.strip().lower()
        # drop leading determiners/stopword-only chunks and generic filler
        words = [w for w in cleaned.split() if w not in EXTRA_STOPWORDS]
        cleaned = " ".join(words)
        if len(cleaned) > 2 and not nlp.vocab[cleaned].is_stop:
            candidates.append(cleaned)

    # Rank by frequency
    counts = Counter(candidates)
    if top_n is None:
        return counts.most_common()
    return counts.most_common(top_n)


def extract_all_concepts(cleaned_text: str) -> dict:
    """
    Input: full cleaned paper text
    Output: dict structured as:
        {
            "safety": [(concept, freq), ...],
            "legal": [(concept, freq), ...],
            "ethical": [(concept, freq), ...],
            "recommendation": [(concept, freq), ...]
        }
    This is the main entry point used by main.py.
    """
    cleaned_text = strip_citations(cleaned_text)
    sections = split_into_sections(cleaned_text)
    concepts = {}
    for section_name, section_text in sections.items():
        concepts[section_name] = extract_concepts(section_text)
    return concepts, sections
