#main.py
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_all_concepts
from NLP.save_results import save_results
from ML_Layer.clustering import build_concept_relationships
from ML_Layer.analysis import tfidf_scores

def run_pipeline(pdf_path):
    # Step 1: extract text
    raw_text = extract_pdf(pdf_path)

    # Step 2: clean text
    cleaned_text = clean_text(raw_text)

    # Step 3: extract concepts by section
    concepts, sections = extract_all_concepts(cleaned_text)

    # Step 4: save results
    save_results(concepts)

    # Step 5: find relationships between concepts
    relationships = build_concept_relationships(cleaned_text, concepts)

    # Step 6: save relationships results
    save_results(relationships, "output/concept_relationships.json")

    # Step 7: TF-IDF scoring
    tfidf = tfidf_scores(sections)

    # Step 8: save TF-IDF scores
    save_results(tfidf, "output/tfidf_scores.json")

    return concepts, relationships


if __name__ == "__main__":
    text, relationships = run_pipeline("input/paper.pdf")

    for section, concepts in text.items():
        print(f"\n{section.upper()}:")
        for concept, freq in concepts:
            print(f"  {concept} ({freq})")


    print(relationships)
    #print(text)