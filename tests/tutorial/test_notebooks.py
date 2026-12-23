"""Check the notebook reading path without requiring Jupyter in the test suite."""

import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = ROOT / "tutorial"
CHAPTERS = ROOT / "docs" / "tutorial"
BOOKS = sorted(TUTORIAL.glob("*.ipynb"))


def test_notebook_indexes_and_chapter_downloads():
    readme = (TUTORIAL / "README.md").read_text(encoding="utf-8")
    index = (CHAPTERS / "notebooks.rst").read_text(encoding="utf-8")
    for book in BOOKS:
        assert f"]({book.name})" in readme
        assert f"<../../tutorial/{book.name}>" in index

    for page in CHAPTERS.glob("*.rst"):
        chapter = page.read_text(encoding="utf-8")
        if not re.search(r"^\d+\. .+\n=+$", chapter, re.MULTILINE):
            continue
        links = re.findall(r"<\.\./\.\./tutorial/([^/>]+\.ipynb)>", chapter)
        assert len(links) == 1, page.name
        book = TUTORIAL / links[0]
        assert book in BOOKS
        assert f"../docs/tutorial/{page.name}" in book.read_text(encoding="utf-8")


@pytest.mark.parametrize("book", BOOKS, ids=lambda path: path.stem)
def test_notebook_cells_and_local_links(book):
    notebook = json.loads(book.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"], start=1):
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            compile(source, f"{book.name} cell {index}", "exec")
            assert all(out["output_type"] != "error" for out in cell["outputs"])
        elif cell["cell_type"] == "markdown":
            for href in re.findall(r"\]\(([^)]+)\)", source):
                if not href.startswith(("https://", "http://", "#")):
                    assert (book.parent / href.split("#")[0]).is_file(), href
