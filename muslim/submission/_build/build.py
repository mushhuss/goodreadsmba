"""Build and run the submission notebooks.

    python muslim/submission/_build/build.py            # build + run all
    python muslim/submission/_build/build.py 5 7        # only notebooks 5 and 7

Each nbN_*.py file holds the cells of one notebook as a list of strings ("md:" = markdown cell).
"""
import importlib
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
NOTEBOOKS = {
    "1": ("nb1_dataset", "1_dataset_and_preprocessing.ipynb"),
    "2": ("nb2_cleaning", "2_cleaning_and_splitting.ipynb"),
    "3": ("nb3_eda", "3_exploratory_data_analysis.ipynb"),
    "4": ("nb4_metrics", "4_evaluation_metrics.ipynb"),
    "5": ("nb5_rules", "5_model_b_v1_association_rules.ipynb"),
    "6": ("nb6_model_a", "6_model_a_star_rating.ipynb"),
    "7": ("nb7_model_b", "7_model_b_advanced.ipynb"),
    "8": ("nb8_final", "8_final_test_results.ipynb"),
}


def build(key):
    module, name = NOTEBOOKS[key]
    sys.path.insert(0, str(HERE))
    cells = importlib.import_module(module).CELLS
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    nb.cells = [nbformat.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbformat.v4.new_code_cell(c.strip())
                for c in cells]
    NotebookClient(nb, timeout=1800, kernel_name="gmba", resources={"metadata": {"path": str(OUT)}}).execute()
    nbformat.write(nb, OUT / name)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    print(f"{name}: {'OK' if not errors else 'ERRORS'}")


if __name__ == "__main__":
    for key in sys.argv[1:] or sorted(NOTEBOOKS):
        if (HERE / f"{NOTEBOOKS[key][0]}.py").exists():
            build(key)
