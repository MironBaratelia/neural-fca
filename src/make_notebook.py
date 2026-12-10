from argparse import ArgumentParser
from tempfile import NamedTemporaryFile

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

from .config import ROOT


def execute():
    path = ROOT / "Neural_FCA.ipynb"
    notebook = nbformat.read(path, as_version=4)
    shell = InteractiveShell.instance()

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        result.raise_error()
        cell.execution_count = result.execution_count
        cell.outputs = [
            nbformat.v4.new_output("stream", name=name, text=value)
            for name, value in (("stdout", captured.stdout), ("stderr", captured.stderr))
            if value
        ]
        cell.outputs.extend(
            nbformat.v4.new_output("display_data", data=out.data, metadata=out.metadata)
            for out in captured.outputs
        )

    nbformat.validate(notebook)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT, delete=False) as f:
        tmp = ROOT / f.name
        try:
            nbformat.write(notebook, f)
            f.close()
            tmp.chmod(path.stat().st_mode & 0o777)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--execute", action="store_true", required=True)
    parser.parse_args()
    execute()
