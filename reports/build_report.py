"""Build report.pdf from report.md. Also copies the notebook's figures into ../images.

    pip install markdown playwright && playwright install chromium
    python build_report.py
"""
import base64
import json
import os
import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "images"
NOTEBOOK = HERE.parent / "notebooks" / "airline_passenger_satisfaction.ipynb"

# figure file in ../images -> a piece of code that identifies the notebook cell that draws it
# (three other images are saved by the notebook itself)
FIGURES = {
    "target": "target_share.plot",
    "distributions": "Continuous variables, full range",
    "ratings": "valid_ratings = raw[RATINGS]",
    "categories": 'for ax, col in zip(axes, ["Gender", "Customer Type"',
    "correlations": "Spearman correlation between numeric and ordinal features",
    "hypotheses": "delay_bins = pd.cut(raw",
    "plane_colors": "pc = pd.crosstab",
    "full_tree": "Unpruned decision tree",
    "tree_grid": "Decision tree grid search",
    "tree": "plot_tree(tree_model",
    "tree_importance": "top 12 feature importances",
    "mlp_loss": "mlp_default = make_pipeline",
    "sweeps": "def sweep(",
    "mlp_confusion": "Tuned MLP: validation confusion matrix",
    "nb_confusion": 'zip(axes, [("Gaussian NB", gnb)',
    "kmeans_vs_labels": "Actual satisfaction, PCA projection",
    "k_scores": "best_k = int(",
    "k_scatter": "K-Means clusters for K = 2 to 9",
    "gmm": "Gaussian Mixture (K=",
    "threshold": "by decision threshold",
    "final_model": "RocCurveDisplay.from_estimator",
}

CSS = """
body { font-family: 'DejaVu Serif', serif; font-size: 10pt; line-height: 1.5; color: #222; }
h1, h2, h3, th, .meta, figcaption { font-family: 'DejaVu Sans', sans-serif; color: #14324f; }
h1 { font-size: 22pt; margin: 0 0 4px; }
h2 { font-size: 13.5pt; border-bottom: 1px solid #14324f; padding-bottom: 3px; margin-top: 20px; break-after: avoid; }
h3 { font-size: 11pt; margin-bottom: 4px; break-after: avoid; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #f2f4f6; }
blockquote { margin: 14px 0; padding: 2px 14px; background: #eef3f7; border-left: 3px solid #14324f; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 10px 0; break-inside: avoid; }
th { background: #14324f; color: white; text-align: left; padding: 4px 6px; }
td { border-bottom: 1px solid #ddd; padding: 4px 6px; }
figure { margin: 12px 0; text-align: center; break-inside: avoid; }
img { max-width: 100%; max-height: 300px; }
figcaption { font-size: 8.5pt; color: #56697c; }
"""


def export_figures():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for name, marker in FIGURES.items():
        cell = next(c for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"]))
        png = next(o["data"]["image/png"] for o in cell["outputs"] if "image/png" in o.get("data", {}))
        (IMAGES / f"{name}.png").write_bytes(base64.b64decode("".join(png)))


def main():
    export_figures()
    text = (HERE / "report.md").read_text(encoding="utf-8")
    # a picture on its own line becomes a figure, with its alt text as the caption
    text = re.sub(r"^!\[(.*?)\]\((.*?)\)$", r'<figure><img src="\2"><figcaption>\1</figcaption></figure>',
                  text, flags=re.M)
    html = f"<meta charset='utf-8'><style>{CSS}</style>" + markdown.markdown(text, extensions=["tables"])
    page_file = HERE / "_report.html"
    page_file.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        page = browser.new_page()
        page.goto(page_file.as_uri())
        page.pdf(path=str(HERE / "report.pdf"), format="A4", print_background=True,
                 margin={"top": "14mm", "bottom": "16mm", "left": "14mm", "right": "14mm"},
                 display_header_footer=True, header_template="<span></span>",
                 footer_template="<div style='width:100%;text-align:center;font-size:7pt;color:#777'>"
                                 "<span class='pageNumber'></span> / <span class='totalPages'></span></div>")
        browser.close()
    page_file.unlink()


if __name__ == "__main__":
    main()
