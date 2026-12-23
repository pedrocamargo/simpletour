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
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ENGINE = ("_rng", "_choice", "_destination", "_detour", "_departure_mode", "_skims")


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
        nbformat.write(nb, notebook)
        print(f"{time.perf_counter() - start:6.1f} s  {script.name}", flush=True)


def api() -> None:
    """Write the API reference pages, their sidebar and objects.json with quartodoc"""
    import griffe
    from quartodoc import Builder

    load = griffe.GriffeLoader.load

    # griffe cannot read the Cython sources of the engine, so their compiled modules are inspected instead
    def load_with_engine(self, *args, **kwargs):
        module = load(self, *args, **kwargs)
        engine = self.modules_collection["simpletour._engine"]
        for name in ENGINE:
            if name in engine.members:
                continue
            compiled = griffe.inspect(name, docstring_parser=griffe.Parser.numpy, parent=engine)
            for function_name, member in compiled.members.items():
                # Cython puts the signature on the first line of the docstring
                if not function_name.startswith("_") and member.kind.value == "function" and member.docstring:
                    member.docstring.value = member.docstring.value.removeprefix(function_name).partition("\n\n")[2]
            engine.set_member(name, compiled)
        return module

    griffe.GriffeLoader.load = load_with_engine
    os.chdir(DOCS)
    shutil.rmtree("api", ignore_errors=True)
    Builder.from_quarto_config("_quarto.yml").build()
    # Quarto names a page without a title after its file: title the browser tab after the first heading instead
    for page in Path("api").glob("*.qmd"):
        text = page.read_text(encoding="utf-8")
        heading = text.partition("\n")[0].removeprefix("# ").partition(" {")[0]
        page.write_text(f'---\npagetitle: "{heading}"\n---\n\n{text}', encoding="utf-8")


def render() -> None:
    """Render the site with Quarto into docs/_site"""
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
