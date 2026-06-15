#text_cleaning.py

import re

def clean_text(text: str) -> str:
    """
    Input: raw extracted text
    Output: normalized clean text
    Preserves sentence structure for NLP pipeline
    """

    if not text:
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Normalize line breaks (keep sentence boundaries usable)
    text = text.replace("\n", " ")

    # 3. Remove extra whitespace and unicode artifacts
    text = re.sub(r"\s+", " ", text)

    return text.strip()