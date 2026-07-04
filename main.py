#main.py
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text


def run_pipeline(pdf_path):
    # Step 1: extract text
    raw_text = extract_pdf(pdf_path)

    # Step 2: clean text
    cleaned_text = clean_text(raw_text)

    return cleaned_text


if __name__ == "__main__":
    text = run_pipeline("input/paper.pdf")
    print(text[:500])