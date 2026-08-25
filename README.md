# NLP Concept Extraction Pipeline
## Description
Creating visuals from the top concepts in a collection of sources about issues using AI in learning technology.

An NLP/ML pipeline that extracts, clusters, and visualizes key concepts from academic PDFs. Built around a research paper on AI in learning technologies, the pipeline processes documents end-to-end, from raw text extraction through concept relationship modeling, and outputs visualizations.

## What it does

1. **Extraction** – Pulls and cleans text from PDFs
2. **Concept extraction** – Identifies key concepts
3. **Relationship modeling** – Trains a Word2Vec model to find semantic relationships between concepts
4. **TF-IDF scoring** – Surfaces the most distinctive terms per section
5. **Clustering** – Groups related concepts using KMeans
6. **Dimensionality reduction** – Projects concepts into 2D space with PCA for visualization
7. **Visualization** – Generates a full set of charts

## Visualizations

- Bar charts of concept frequency by section
- TF-IDF heatmap across sections
- Word clouds per section
- Network graph of concept relationships
- Scatter plot of clusters (PCA-reduced)
- Dendrogram of concept similarity (Word2Vec)
- Sunburst chart for exploring the concept hierarchy

## Tech stack

- **NLP:** extraction/cleaning pipeline, Word2Vec
- **ML:** scikit-learn (KMeans, PCA), TF-IDF
- **Visualization:** Matplotlib, Seaborn, NetworkX, WordCloud


## Roadmap
May test out more visuals in the future.
May iterate on the sunburst to make the concepts fit better and to display it.

## Project status
Done for now. 
