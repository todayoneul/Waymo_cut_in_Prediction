"""# %%로 구분된 원본에서 노트북을 만든다. 기존 노트북을 덮어쓰면 실행 결과가 지워진다."""
import json
import re
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent / "notebooks"


def notebook(source):
    cells = []
    for index, block in enumerate(re.split(r"^# %%", source.read_text(encoding="utf-8"), flags=re.M)[1:]):
        header, _, body = block.partition("\n")
        cell = dict(id=f"{source.stem}-{index}", metadata={})
        if "[markdown]" in header:
            cell["cell_type"] = "markdown"
            body = "\n".join(line.removeprefix("# ").removesuffix("\r") if line != "#" else ""
                             for line in body.splitlines())
        else:
            compile(body, str(source), "exec")
            cell.update(cell_type="code", execution_count=None, outputs=[])
        cell["source"] = body.strip("\n").splitlines(keepends=True)
        cells.append(cell)
    kernel = dict(name="python3", display_name="Python 3 (part_b)", language="python")
    return dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": kernel}, cells=cells)


if __name__ == "__main__":
    for source in sorted((NOTEBOOKS / "source").glob("*.py")):
        target = NOTEBOOKS / (source.stem + ".ipynb")
        book = notebook(source)
        target.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(target.name)
