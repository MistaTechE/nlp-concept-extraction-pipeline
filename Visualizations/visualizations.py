#visualization.py
import matplotlib
matplotlib.use("Agg")
import json
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from wordcloud import WordCloud
from scipy.cluster.hierarchy import dendrogram, linkage
from ML_Layer.kmeans_clustering import get_concept_vector

def visualizations(model):
    """
    Runs all visualization functions, generating every static chart
    and saving each one to the output folder.
    """
    bar_chart_concepts()
    heatmap_tfidf()
    wordclouds_by_section()
    wordclouds_by_section(input_path="output/tfidf_scores.json", output_path="output/visualizations_output/wordclouds_tfidf.png")
    network_graph_relationships()
    scatter_plot_clusters()
    dendrogram_concepts(model)

def dendrogram_concepts(model, concepts_path="output/paper_mapper.json", output_path="output/visualizations_output/dendrogram.png"):
    """
    Input: trained Word2Vec model, path to paper_mapper.json (for concept list)
    Output: saves a dendrogram to output_path
    Shows hierarchical relationships between concepts - which ones are
    most similar and merge together first, versus which stay separate
    until much later (less related).
    """
    with open(concepts_path, "r") as f:
        concepts_by_section = json.load(f)

    all_concepts = set()
    for section, concept_list in concepts_by_section.items():
        for concept, freq in concept_list:
            all_concepts.add(concept)

    concept_list = []
    vectors = []
    for concept in all_concepts:
        vec = get_concept_vector(model, concept)
        if vec is not None:
            concept_list.append(concept)
            vectors.append(vec)

    linked = linkage(vectors, method="average")

    plt.figure(figsize=(10, 8))
    dendrogram(linked, labels=concept_list, orientation="right")
    plt.title("Concept Hierarchy (Word2Vec similarity)", fontsize=14, fontweight="bold")
    plt.xlabel("Distance (lower = more similar)")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

def bar_chart_concepts(input_path="output/paper_mapper.json", output_path="output/visualizations_output/bar_chart.png"):
    """
    Input: path to paper_mapper.json (concepts by section, with frequency)
    Output: saves a matplotlib bar chart to output_path
    Shows concept frequency per section, one subplot per section.
    """
    with open(input_path, "r") as f:
        data = json.load(f)

    sections = list(data.keys())
    fig, axes = plt.subplots(1, len(sections), figsize=(20, 5))

    for ax, section in zip(axes, sections):
        concepts = data[section]
        labels = [c[0] for c in concepts]
        values = [c[1] for c in concepts]

        ax.barh(labels, values, color="steelblue")
        ax.set_title(section.upper())
        ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def heatmap_tfidf(input_path="output/tfidf_scores.json", output_path="output/visualizations_output/heatmap.png"):
    """
    Input: path to tfidf_scores.json (distinctive words by section)
    Output: saves a seaborn heatmap to output_path
    Shows TF-IDF score for each word across each section, as a grid.
    Words not present in a section are shown as 0.
    """
    with open(input_path, "r") as f:
        data = json.load(f)

    sections = list(data.keys())
    all_words = sorted({word for section in sections for word, score in data[section]})

    matrix = []
    for section in sections:
        section_scores = dict(data[section])
        row = [section_scores.get(word, 0) for word in all_words]
        matrix.append(row)

    plt.figure(figsize=(max(10, len(all_words) * 0.6), 4))
    sns.heatmap(matrix, xticklabels=all_words, yticklabels=[s.upper() for s in sections],
                cmap="YlOrRd", annot=True, fmt=".2f", cbar=True)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def wordclouds_by_section(input_path="output/paper_mapper.json", output_path="output/visualizations_output/wordclouds.png"):
    """
    Input: path to paper_mapper.json (concepts by section, with frequency)
    Output: saves a grid of word clouds (one per section) to output_path
    Word size reflects frequency within that section.
    """
    with open(input_path, "r") as f:
        data = json.load(f)

    sections = list(data.keys())
    fig, axes = plt.subplots(1, len(sections), figsize=(20, 5))

    for ax, section in zip(axes, sections):
        freq_dict = dict(data[section])
        wc = WordCloud(width=400, height=400, background_color="white").generate_from_frequencies(freq_dict)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(section.upper())
        ax.axis("off")
        # Add a border around each subplot to visually separate them
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(wspace=0.15)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def network_graph_relationships(input_path="output/concept_relationships.json", output_path="output/visualizations_output/network_graph.png"):
    """
    Input: path to concept_relationships.json (source/target/similarity)
    Output: saves a networkx graph to output_path
    Nodes are concepts, edges represent similarity, edge thickness
    reflects similarity strength.
    """
    with open(input_path, "r") as f:
        relationships = json.load(f)

    G = nx.Graph()
    for rel in relationships:
        G.add_edge(rel["source"], rel["target"], weight=rel["similarity"])

    pos = nx.kamada_kawai_layout(G)
    #pos = nx.spring_layout(G, seed=42)
    weights = [G[u][v]["weight"] * 5 for u, v in G.edges()]

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_nodes(G, pos, node_color="steelblue", node_size=800)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def scatter_plot_clusters(coords_path="output/concept_coordinates.json", clusters_path="output/concept_clusters.json", output_path="output/visualizations_output/scatter_plot.png"):
    """
    Input: paths to concept_coordinates.json (x,y per concept) and
    concept_clusters.json (cluster id per concept)
    Output: saves a matplotlib scatter plot to output_path
    Points are positioned by PCA coordinates and colored by KMeans cluster.
    """
    with open(coords_path, "r") as f:
        coords = json.load(f)
    with open(clusters_path, "r") as f:
        clusters = json.load(f)

    cluster_lookup = {item["concept"]: item["cluster"] for item in clusters}

    x_vals = [c["x"] for c in coords]
    y_vals = [c["y"] for c in coords]
    labels = [c["concept"] for c in coords]
    colors = [cluster_lookup.get(label, -1) for label in labels]

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(x_vals, y_vals, c=colors, cmap="tab10", s=100)

    for x, y, label in zip(x_vals, y_vals, labels):
        plt.annotate(label, (x, y), fontsize=7, alpha=0.8)

    plt.title("Concept Map (PCA position, KMeans color)")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()