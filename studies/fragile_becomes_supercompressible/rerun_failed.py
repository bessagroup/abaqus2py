"""Select the designs of a run that have no result, and merge their re-run.

A design failed when its ``coilable`` cell is empty. The job status does not
show this, because the pipeline re-opens all jobs between the steps.

Usage (from this study directory, in the repo environment)::

    python rerun_failed.py select <run_dir> <out_dir> [--ids-file ids.txt]
    python main.py '~experimentdata.from_sampling' \\
        ++experimentdata.from_file=<out_dir> ...
    python rerun_failed.py merge <run_dir> <rerun_dir> <out_dir>

``select`` writes an ExperimentData with the inputs of the failed designs
only. f3dasm numbers the rows of a stored ExperimentData from 0, so the
re-run cannot keep the design IDs. ``select`` writes them to
``design_ids.csv``, and ``merge`` reads that file to put each result back in
the row of its design.

``merge`` writes a complete experiment_data folder to ``<out_dir>`` and does
not change ``<run_dir>`` or ``<rerun_dir>``. Copy ``design_ids.csv`` from the
folder of ``select`` to ``<rerun_dir>`` first.
"""

#                                                                       Modules
# =============================================================================

from __future__ import annotations

# Standard
import argparse
import json
import shutil
from pathlib import Path

# Third-party
import pandas as pd

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================
#
# =============================================================================

DATA = "experiment_data"
ID_FILE = "design_ids.csv"


def _read(run_dir: Path, table: str) -> pd.DataFrame:
    # Text cells: a merge must not change the digits of the other rows.
    df = pd.read_csv(
        run_dir / DATA / f"{table}.csv",
        index_col=0,
        dtype=str,
        keep_default_na=False,
    )
    # From pandas 3, dtype=str also applies to the index: design IDs are int.
    df.index = df.index.astype(int)
    return df


def select(
    run_dir: Path, out_dir: Path, ids: list[int] | None = None
) -> list[int]:
    """Write the failed designs of ``run_dir`` as a new ExperimentData.

    Parameters
    ----------
    run_dir : Path
        Run folder that holds ``experiment_data/``.
    out_dir : Path
        Folder to write the new ExperimentData and ``design_ids.csv`` to.
    ids : list[int], optional
        Take only these designs. All of them must have failed.

    Returns
    -------
    list[int]
        The selected design IDs, in the row order of the new ExperimentData.
    """
    inputs, outputs = _read(run_dir, "input"), _read(run_dir, "output")
    if not inputs.index.equals(outputs.index):
        raise ValueError("input.csv and output.csv have different rows")
    failed = outputs.index[outputs["coilable"] == ""]
    if ids is not None:
        done = sorted(set(ids) - set(failed))
        if done:
            raise ValueError(f"these designs have a result: {done[:10]}")
        failed = pd.Index(ids)

    data_dir = out_dir / DATA
    data_dir.mkdir(parents=True)
    new_index = pd.RangeIndex(len(failed))
    inputs.loc[failed].set_axis(new_index).to_csv(data_dir / "input.csv")
    pd.DataFrame(index=new_index).to_csv(data_dir / "output.csv")
    pd.Series("OPEN", index=new_index, name="0").to_csv(data_dir / "jobs.csv")
    domain = json.loads((run_dir / DATA / "domain.json").read_text())
    domain["output_space"] = {}
    (data_dir / "domain.json").write_text(json.dumps(domain, indent=4))
    pd.Series(failed, index=new_index, name="design_id").to_csv(
        out_dir / ID_FILE
    )
    return failed.tolist()


def merge(run_dir: Path, rerun_dir: Path, out_dir: Path) -> int:
    """Combine a run and the re-run of its failed designs.

    Parameters
    ----------
    run_dir : Path
        The first run.
    rerun_dir : Path
        The finished re-run, with ``design_ids.csv``.
    out_dir : Path
        Folder to write the merged ``experiment_data/`` to.

    Returns
    -------
    int
        Number of designs that got a result from the re-run.
    """
    old_in, old_out = _read(run_dir, "input"), _read(run_dir, "output")
    new_in, new_out = _read(rerun_dir, "input"), _read(rerun_dir, "output")
    ids = pd.read_csv(rerun_dir / ID_FILE, index_col=0)["design_id"]
    if not (len(ids) == len(new_in) == len(new_out)) or ids.duplicated().any():
        raise ValueError(f"{ID_FILE} does not match the re-run")

    # The inputs must agree, or the ID table belongs to another re-run.
    # f3dasm rewrites the numbers, so compare values and not text.
    floats = [c for c in new_in if c.startswith("ratio_")] + ["imperfection"]
    a = old_in.loc[ids, floats].astype(float).to_numpy()
    b = new_in[floats].astype(float).to_numpy()
    if not (abs(a - b) <= 1e-9 * abs(a)).all():
        raise ValueError("the inputs of the re-run differ from the run")
    if (old_out.loc[ids, "coilable"] != "").any():
        raise ValueError("the re-run holds designs that have a result")
    if set(new_out.columns) - set(old_out.columns):
        raise ValueError("the re-run has output columns that the run lacks")

    out_data = out_dir / DATA
    shutil.copytree(run_dir / DATA, out_data)

    solved = new_out["coilable"] != ""
    for column in new_out.columns:
        cells = new_out.loc[solved, column].copy()
        folder = rerun_dir / DATA / column
        if folder.is_dir():  # one .npy file per design
            (out_data / column).mkdir(exist_ok=True)
            for row in cells.index[cells != ""]:
                name = f"{column}/{ids[row]}.npy"
                shutil.copy2(rerun_dir / DATA / cells[row], out_data / name)
                cells[row] = name
        old_out.loc[ids[cells.index], column] = cells.to_numpy()
    old_out.to_csv(out_data / "output.csv")
    shutil.copy2(rerun_dir / ID_FILE, out_dir / ID_FILE)
    return int(solved.sum())


def main() -> None:
    """Parse arguments and run ``select`` or ``merge``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("run_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--ids-file", type=Path, help="one design ID per line")
    p = sub.add_parser("merge")
    p.add_argument("run_dir", type=Path)
    p.add_argument("rerun_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    if args.command == "select":
        ids = None
        if args.ids_file is not None:
            ids = [int(i) for i in args.ids_file.read_text().split()]
        n = len(select(args.run_dir, args.out_dir, ids))
        print(f"Wrote {n} designs to {args.out_dir}")
    else:
        n = merge(args.run_dir, args.rerun_dir, args.out_dir)
        print(f"Merged the results of {n} designs into {args.out_dir}")


if __name__ == "__main__":
    main()
