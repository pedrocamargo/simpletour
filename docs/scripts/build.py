"""Build the documentation site: execute the gallery examples, generate the API reference and render with Quarto.

    scripts\\dev.bat python docs/scripts/build.py [examples] [api] [render]

Without arguments the three steps run in that order. The site is written to docs/_site.
"""

import argparse
import base64
import io
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]


def examples() -> None:
    """Turn every examples/plot_<name>.py into an executed <name>.ipynb and its <name>.jpg thumbnail

    The thumbnail is the first image output, or the N-th one with a `# thumbnail: N` comment in the script. The other
    scripts of the folder are modules that the examples import, offered for download with the examples that do.
    Notebooks and thumbnails without a script are removed.
    """
    import jupytext
    import nbformat
    from nbclient import NotebookClient
    from PIL import Image

    os.environ["JUPYTER_PATH"] = str(Path(sys.prefix) / "share" / "jupyter")  # this environment's kernel
    os.environ["AEQ_SHOW_PROGRESS"] = "FALSE"  # no progress bars in the pages
    folder = DOCS / "examples"
    modules = sorted(path for path in folder.glob("*.py") if not path.name.startswith("plot_"))
    scripts = sorted(folder.glob("plot_*.py"))
    names = {script.stem.removeprefix("plot_") for script in scripts}
    for output in [*folder.glob("*.ipynb"), *folder.glob("*.jpg")]:  # Quarto would still render a removed example
        if output.stem not in names:
            output.unlink()
    for script in scripts:
        start = time.perf_counter()
        notebook = script.with_name(script.stem.removeprefix("plot_") + ".ipynb")
        nb = jupytext.read(script)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        source = script.read_text(encoding="utf-8")
        imported = [m.name for m in modules if re.search(rf"^(?:from|import) {m.stem}\b", source, re.MULTILINE)]
        links = [
            f'[Jupyter notebook]({notebook.name}){{download="{notebook.name}" data-noresolveinput="true"}}',
            f'[Python script]({script.name}){{download="{script.name}"}}',
            *(f'[{name}]({name}){{download="{name}"}}' for name in imported),
        ]
        nb.cells.append(nbformat.v4.new_markdown_cell(f"## Download\n\n{' | '.join(links)}"))
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(folder)}}).execute()

        images = [
            output["data"]["image/png"]
            for cell in nb.cells
            if cell.cell_type == "code"
            for output in cell.outputs
            if "image/png" in output.get("data", {})
        ]
        front_matter = nb.cells[0].source.split("\n")
        front_matter[-1:-1] = [f"resources: [{', '.join([script.name, notebook.name, *imported])}]"]
        if images:
            marks = [
                int(line.split(":")[1]) for c in nb.cells for line in c.source.split("\n") if "# thumbnail:" in line
            ]
            image = Image.open(io.BytesIO(base64.b64decode(images[marks[0] - 1 if marks else 0]))).convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            image.thumbnail((800, 800))
            image.convert("RGB").save(notebook.with_suffix(".jpg"), quality=85)
            front_matter[-1:-1] = [f"image: {notebook.stem}.jpg"]
        nb.cells[0].source = "\n".join(front_matter)
        for cell in nb.cells:  # Quarto draws Mermaid from a {mermaid} fence, Jupyter and GitHub from a mermaid one
            for output in cell.get("outputs", []):
                text = output.get("data", {}).get("text/markdown", "")
                if text.startswith("```mermaid"):
                    output["data"]["text/markdown"] = text.replace("```mermaid", "```{mermaid}", 1)
        nbformat.write(nb, notebook)
        print(f"{time.perf_counter() - start:6.1f} s  {script.name}", flush=True)


def api() -> None:
    """Write the API reference pages, their sidebar and objects.json with quartodoc"""
    from quartodoc import Builder

    os.chdir(DOCS)
    shutil.rmtree("api", ignore_errors=True)
    Builder.from_quarto_config("_quarto.yml").build()
    # Quarto names a page without a title after its file: title the browser tab after the first heading instead
    for page in Path("api").glob("*.qmd"):
        text = page.read_text(encoding="utf-8")
        # quartodoc links an attribute's table row to a section that it doesn't write: anchor the row itself
        for name, anchor in re.findall(r"^\| \[(\w+)\]\(#([\w.]+)\)", text, re.MULTILINE):
            if f"{{ #{anchor} }}" not in text:
                text = text.replace(f"[{name}](#{anchor})", f"[{name}]{{#{anchor}}}")
        heading = text.partition("\n")[0].removeprefix("# ").partition(" {")[0]
        if page.name == "index.qmd":
            text += (
                "\n<script>\n"
                "(function () {\n"
                '  var index = document.querySelector("main.content section.doc-index");\n'
                "  if (!index) return;\n"
                '  var filter = document.createElement("input");\n'
                '  filter.type = "search";\n'
                '  filter.className = "api-filter";\n'
                '  filter.placeholder = "Filter classes and functions";\n'
                '  filter.setAttribute("aria-label", "Filter classes and functions");\n'
                '  index.insertBefore(filter, index.querySelector(":scope > section"));\n'
                '  filter.addEventListener("input", function () {\n'
                "    var q = filter.value.trim().toLowerCase();\n"
                '    index.querySelectorAll(":scope > section").forEach(function (s) {\n'
                '      var section = s.querySelector("h2").textContent.toLowerCase().indexOf(q) !== -1;\n'
                "      var shown = 0;\n"
                '      s.querySelectorAll("tbody tr").forEach(function (tr) {\n'
                "        tr.hidden = !(section || tr.textContent.toLowerCase().indexOf(q) !== -1);\n"
                "        if (!tr.hidden) shown++;\n"
                "      });\n"
                "      s.hidden = !shown;\n"
                "    });\n"
                "  });\n"
                "})();\n"
                "</script>\n"
            )
        page.write_text(f'---\npagetitle: "{heading}"\n---\n\n{text}', encoding="utf-8")


def bundle() -> None:
    """Write the Python that the Explore page runs in the browser, and copy the example model it offers"""
    package = DOCS.parent / "src" / "simpletour"
    with zipfile.ZipFile(DOCS / "explore" / "simpletour_views.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*.py")):
            name = path.relative_to(package)
            if name == Path("__init__.py"):  # the package's own imports the compiled engine
                archive.writestr("simpletour/__init__.py", "")
            elif name.parts[0] != "_engine":
                archive.write(path, Path("simpletour") / name)
        archive.write(DOCS / "files" / "_charts.py", "_charts.py")
        archive.write(DOCS / "explore" / "explore.py", "explore.py")
    shutil.copy(package / "examples" / "mount_isa.zip", DOCS / "explore")


def render() -> None:
    """Render the site with Quarto into docs/_site"""
    bundle()
    quarto = shutil.which("quarto")
    if quarto is None:
        sys.exit("Quarto is not on PATH: https://quarto.org/docs/download/")
    os.environ["QUARTO_PYTHON"] = sys.executable  # the pages with code run in this environment
    subprocess.run([quarto, "render", str(DOCS)], check=True)


def main() -> None:
    steps = {"examples": examples, "api": api, "render": render}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", metavar="step", help=f"{', '.join(steps)} (default: all)")
    chosen = parser.parse_args().steps or list(steps)
    unknown = [step for step in chosen if step not in steps]
    if unknown:
        parser.error(f"unknown step {unknown[0]!r}")
    for name, step in steps.items():
        if name in chosen:
            step()


if __name__ == "__main__":
    main()
