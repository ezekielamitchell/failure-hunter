"""Execute the standalone notebook in a fresh kernel and retain its outputs."""
import argparse
import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import time
import nbformat
from nbclient import NotebookClient
from traitlets.config import Config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", nargs="?", default="failure_hunter.ipynb")
    parser.add_argument("--output", default=None)
    parser.add_argument("--transport", choices=["tcp", "ipc", "inprocess"], default="tcp",
                        help="ipc uses Unix sockets; inprocess uses fresh-process IPython without sockets.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = (root / args.notebook).resolve()
    output = (root / args.output).resolve() if args.output else source
    # One BLAS thread avoids hardware-dependent oversubscription for small MLPs.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    started = time.perf_counter()
    def progress(cell, cell_index, **kwargs):
        title = cell.source.strip().splitlines()[0] if cell.source.strip() else "empty cell"
        print(f"cell {cell_index + 1}/{len(notebook.cells)}: {title[:90]}", flush=True)
    try:
        if args.transport == "inprocess":
            # A documented IPython execution engine is the fallback when the
            # environment denies all socket binding. This script itself starts
            # in a fresh Python process; no interactive session state is reused.
            from IPython.terminal.interactiveshell import TerminalInteractiveShell
            from IPython.utils.capture import capture_output
            shell = TerminalInteractiveShell.instance(simple_prompt=True, colors="nocolor")
            # A terminal shell defaults to text only. Enable the notebook MIME
            # formatters so captured Matplotlib plots retain their PNG payloads.
            shell.display_formatter.active_types = list(shell.display_formatter.formatters)
            os.chdir(root)
            for index, cell in enumerate(notebook.cells):
                progress(cell, index)
                if cell.cell_type != "code":
                    continue
                cell_started = time.perf_counter()
                count = shell.execution_count
                with capture_output(stdout=True, stderr=True, display=True) as captured:
                    execution = shell.run_cell(cell.source, store_history=True)
                cell.execution_count = count
                cell.outputs = []
                if captured.stdout:
                    cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
                if captured.stderr:
                    cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
                for display in captured.outputs:
                    cell.outputs.append(nbformat.v4.new_output("display_data", data=display.data, metadata=display.metadata))
                cell.metadata["execution_seconds"] = time.perf_counter() - cell_started
                if execution.error_before_exec or execution.error_in_exec:
                    execution.raise_error()
        else:
            config = Config()
            config.KernelManager.transport = args.transport
            if args.transport == "ipc":
                config.KernelManager.ip = str(root / "review" / "fh-kernel")
                (root / "review").mkdir(parents=True, exist_ok=True)
            client = NotebookClient(notebook, timeout=1200, kernel_name="python3", config=config,
                                    resources={"metadata": {"path": str(root)}},
                                    allow_errors=False, record_timing=True,
                                    on_cell_start=progress)
            client.execute()
    except Exception:
        failed = root / "review" / "failed-execution.ipynb"
        failed.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, failed)
        raise
    nbformat.write(notebook, output)
    receipt_path = root / "results" / "run_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        receipt["environment"].update({name.replace("-", "_"): version(name)
                                        for name in ["ipython", "nbformat", "nbclient", "ipykernel"]})
        receipt["execution"] = dict(mode="fresh-process IPython" if args.transport == "inprocess" else "nbclient fresh kernel",
                                   transport=args.transport, fresh_process=True,
                                   blas_threads=1,
                                   code_cells=sum(c.cell_type == "code" for c in notebook.cells),
                                   runner_seconds=time.perf_counter() - started,
                                   notebook_code_sha256=hashlib.sha256("\n".join(c.source for c in notebook.cells if c.cell_type == "code").encode()).hexdigest())
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"Saved executed notebook with all outputs ({time.perf_counter() - started:.1f} s).", flush=True)


if __name__ == "__main__":
    main()
