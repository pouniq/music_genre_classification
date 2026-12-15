import nbformat
from pathlib import Path

notebook_path = Path("SVC_expriments.ipynb")

notebook = nbformat.read(
    notebook_path,
    as_version=4
)

for i, cell in enumerate(notebook.cells):
    print(f"\n--- Cell {i} ---")

    if cell.cell_type == "code":
        print(cell.source)

        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                print(output.text)

            elif output.output_type == "execute_result":
                print(output.data.get("text/plain", ""))

            elif output.output_type == "display_data":
                print(output.data.get("text/plain", ""))
