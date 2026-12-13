# PTPG Floorplan Solver

A Python solver for placing rectangular rooms in rectilinear plots with specified adjacency and interior-room constraints. Includes a command-line interface and a local browser interface.

## Setup

Keep `ptpg.py`, `packer_ui.py` and `requirements.txt` in the same directory. Python 3.13 was used for testing.

```sh
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```sh
source .venv/bin/activate
```

Install dependencies:

```sh
python -m pip install -r requirements.txt
```

## Command-line solver

```sh
python ptpg.py
```

Choose an example number from the displayed menu, `a` to run all examples, or `c` to enter a custom example. The default search limit is 60 seconds per example. Successful runs save layout images; after an individual successful run, enter a number at the prompt to request more layouts, or press Enter to skip.

For a custom test, enter:

```text
polygon: [(0,0),(6,0),(6,6),(0,6)]
rects: {0:(1,1),1:(1,1),2:(1,1),3:(1,1)}
required_adjacency: [(0,1),(1,2),(2,3)]
interior rects: []
```

## Browser interface

```sh
python packer_ui.py
```

Open http://localhost:8765 if the browser does not open automatically. Select a built-in example or load a JSON input. Edit the plot, rooms, adjacency matrix and interior flags as needed, then click Run. After a successful search, use Find more layouts to request alternatives. The number returned may be smaller than requested. Stop the server with Ctrl+C.

To use another port: `python packer_ui.py --port 9000`.

## Manual UI checks

1. Start the UI and confirm the default time limit is 60 seconds.
2. Select an example, change a room dimension or adjacency, and confirm the modification note updates. Revert the change and confirm the note clears.
3. Save a JSON input, select a different built-in example, then load the saved file. Confirm the dropdown clears and the saved input is restored.
4. Run a feasible example and check the displayed verification counts are zero. Request additional layouts and inspect the results.
5. Run an invalid input and confirm validation prevents the search. Try Stop during a longer search.

## Interpreting results

A successful result is a feasible layout on the normalized lattice. A completed unsuccessful search establishes infeasibility on that lattice only; a timeout is inconclusive. Continuous placements outside the chosen grid may be missed. The time limit is a search deadline, not a strict process-level wall-clock guarantee.

## Optional hole-free mode

Select Yes for Require hole-free packing in the UI (or answer y at the command-line prompt). This enables the triangular bounded-face graph pre-check, forbids all contact between non-adjacent rooms, and rejects enclosed unused regions. External unused space is allowed. The default is No. JSON inputs may specify `"hole_free": true`. The graph check is necessary, not sufficient, and is subject to the search deadline.
