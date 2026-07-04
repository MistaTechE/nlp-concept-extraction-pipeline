#save_results.py
import json


def save_results(results, output_path="output/paper_mapper.json"):
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)