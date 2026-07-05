#main.py
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_all_concepts
from NLP.save_results import save_results

def run_pipeline(pdf_path):
    # Step 1: extract text
    raw_text = extract_pdf(pdf_path)

    # Step 2: clean text
    cleaned_text = clean_text(raw_text)

    # Step 3: extract concepts by section
    concepts = extract_all_concepts(cleaned_text)

    # Step 4: save results
    save_results(concepts)

    return concepts


if __name__ == "__main__":
    text = run_pipeline("input/paper.pdf")

    for section, concepts in text.items():
        print(f"\n{section.upper()}:")
        for concept, freq in concepts:
            print(f"  {concept} ({freq})")

    #print(text)