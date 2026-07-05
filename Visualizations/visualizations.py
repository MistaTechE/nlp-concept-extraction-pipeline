#visualization.py
import matplotlib
matplotlib.use("Agg")
import json
import matplotlib.pyplot as plt

def visualizations():
    """
    Runs all visualization functions, generating every static chart
    and saving each one to the output folder.
    """
    bar_chart_concepts()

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