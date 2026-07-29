#app.py
import json
import dash
from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go


def load_concepts(path="output/paper_mapper.json"):
    with open(path, "r") as f:
        return json.load(f)


def build_sunburst_figure(data):
    labels = ["Learning Technology"]
    parents = [""]
    values = [0]

    section_totals = []
    for section, concepts in data.items():
        total = sum(freq for concept, freq in concepts)
        section_totals.append(total)
        labels.append(section.upper())
        parents.append("Learning Technology")
        values.append(total)

        for concept, freq in concepts:
            labels.append(concept)
            parents.append(section.upper())
            values.append(freq)

    values[0] = sum(section_totals)

    fig = go.Figure(go.Sunburst(
        labels=labels,
        parents=parents,
        values=values,
        branchvalues="total",
    ))
    fig.update_layout(margin=dict(t=30, l=0, r=0, b=0))
    return fig


app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

concepts_data = load_concepts()

app.layout = dbc.Container([
    html.H1("Concept Explorer", className="header-title"),
    dcc.Graph(figure=build_sunburst_figure(concepts_data)),
], fluid=True)


if __name__ == "__main__":
    app.run(debug=True)