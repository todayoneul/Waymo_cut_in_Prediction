"""notebooks/source/*.py(# %% 셀 구분)를 notebooks/*.ipynb로 바꾼다. 원본은 .py이고 노트북은 여기서 만든다.

사용: 저장소 루트에서 `uv run python build_notebooks.py [이름 ...]` (이름을 주지 않으면 전부)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_DIR, NOTEBOOK_DIR = HERE / "notebooks/source", HERE / "notebooks"


def split_cells(text):
    cells = []
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        if "[markdown]" in header:
            lines = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.rstrip().splitlines()]
            cells.append(("markdown", "\n".join(lines).strip()))
        else:
            cells.append(("code", body.strip("\n")))
    return cells


def build(name):
    cells = split_cells((SOURCE_DIR / f"{name}.py").read_text(encoding="utf-8"))
    notebook = {"cells": [], "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    for i, (kind, body) in enumerate(cells):
        if kind == "code":
            compile(body, name, "exec")   # 문법 오류가 있으면 여기서 멈춘다
        cell = {"cell_type": kind, "id": f"{name}-{i:02d}", "metadata": {}, "source": body.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook["cells"].append(cell)
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(HERE)}: 셀 {len(cells)}개")


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(p.stem for p in SOURCE_DIR.glob("*.py")):
        build(name)
