"""노트북과 보고서 그림에서 함께 쓰는 함수."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BLUE = "#365DB8"
TEAL = "#00796D"
NAVY = "#1B3451"


def read_result(name):
    path = ROOT / "results" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def table(header, rows):
    from IPython.display import Markdown, display

    lines = [header, ["---"] * len(header), *rows]
    display(Markdown("\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)))


def axes(size=(9, 3.8)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    ax = fig.subplots()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CCD6E2")
    ax.tick_params(colors=NAVY, length=0, pad=7)
    ax.set_axisbelow(True)
    return ax


def save_figure(ax, name, *, report=False):
    folder = ROOT / "figures"
    if report:
        folder /= "report"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    ax.figure.savefig(path, dpi=160)
    return path
