#main.py
from NLP.extraction import extract_pdf
from NLP.text_cleaning import clean_text
from NLP.concept_extraction import extract_all_concepts
from NLP.save_results import save_results
from NLP.references import process_references, process_references_by_keyword
from ML_Layer.concept_relationships import build_concept_relationships
from ML_Layer.tfidf import tfidf_scores
from ML_Layer.kmeans_clustering import cluster_concepts
from ML_Layer.dimensionality_reduction import reduce_concepts_to_2d
from Visualizations.visualizations import visualizations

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
    relationships, model = build_concept_relationships(cleaned_text, concepts)

    # Step 6: save relationships results
    save_results(relationships, "output/concept_relationships.json")

    # Step 7: TF-IDF scoring
    tfidf = tfidf_scores(sections)

    # Step 8: save TF-IDF scores
    save_results(tfidf, "output/tfidf_scores.json")

    # Step 9: cluster concepts with KMeans
    clusters = cluster_concepts(cleaned_text, concepts)

    # Step 10: save concept clusters
    save_results(clusters, "output/concept_clusters.json")

    # Step 11: reduce concepts to 2D coordinates
    coords_2d = reduce_concepts_to_2d(cleaned_text, concepts)

    # Step 12: save concept coordinates
    save_results(coords_2d, "output/concept_coordinates.json")

    # Step 13: create visualizations
    visualizations(model)

    # Step 14: process reference papers
    reference_concepts = process_references(min_freq=3)
    save_results(reference_concepts, "output/reference_concepts.json")

    # Step 15: process reference papers by keyword proximity
    reference_by_keyword = process_references_by_keyword()
    save_results(reference_by_keyword, "output/reference_by_keyword.json")

    return concepts, relationships

if __name__ == "__main__":
    text, relationships = run_pipeline("input/paper.pdf")

    for section, concepts in text.items():
        print(f"\n{section.upper()}:")
        for concept, freq in concepts:
            print(f"  {concept} ({freq})")