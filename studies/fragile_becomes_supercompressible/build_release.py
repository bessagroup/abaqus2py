"""Build the release folder of the supercompressible dataset.

Usage (from this study directory, in the repo environment)::

    python build_release.py build <3d_run_dir> <7d_run_dir> <out_dir> \\
        --tag v1.3.0
    python build_release.py check <3d_run_dir> <7d_run_dir> <out_dir>

``build`` reads the two run folders and writes a new folder::

    <out_dir>/
        README.md        # dataset card, from release_card.md
        MANIFEST.json    # sources, counts and sizes
        SHA256SUMS       # sha256sum -c format
        3d.zip, 7d.zip   # experiment_data and designs.csv
        code.zip         # study and Abaqus scripts of the release tag

The run folders are only read. Compared with a run, ``output.csv`` loses the
column ``lin_buckle_odb``, which holds dead paths, and gains the columns
``result_status`` and ``max_compression``. All other cells keep their text.
Only files that ``output.csv`` names go into the archives, so backups and
logs stay out.

``check`` unpacks the archives, loads them with f3dasm, compares them with
the run folders, and searches all files for private paths.
"""

#                                                                       Modules
# =============================================================================

from __future__ import annotations

# Standard
import argparse
import getpass
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template

# Third-party
import numpy as np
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
DROPPED = "lin_buckle_odb"
CERTAIN_COMPRESSION = 0.8
CODE_PATHS = (
    "LICENSE",
    "scripts",
    "studies/fragile_becomes_supercompressible",
)
STATUSES = ("complete", "not_coilable", "buckling_failed", "riks_failed")
PRIVATE = re.compile(
    rb"/(?:oscar|users|home|scratch|tmp)/[^\s\"',;]*"
    rb"|\b(?:node|gpu|login)\d{3,}\b|[\w-]+\.ccv\.brown\.edu"
)
ZIP_DATE = (2026, 12, 24, 0, 0, 0)  # fixed, so equal input gives equal bytes


def read_table(path: Path) -> pd.DataFrame:
    """Read a table as text, so that writing it back changes no digits."""
    df = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
    df.index = df.index.astype(int)
    return df


def result_status(coilable: str, displacement: str) -> str:
    """Say why a design has a result or not.

    Parameters
    ----------
    coilable : str
        Cell of the ``coilable`` column.
    displacement : str
        Cell of the ``U`` column, which is empty without a Riks result.
    """
    if coilable == "":
        return "buckling_failed"
    if float(coilable) == 0:
        return "not_coilable"
    return "complete" if displacement else "riks_failed"


def max_compression(U: np.ndarray, pitch: float) -> float:
    """Return the largest compression, as a fraction of the height.

    Compression is a negative axial displacement (last row of ``U``). The
    sign matters: in some 7D designs the path turns around and stretches the
    structure to many times its height.
    """
    return float(np.max(-U[-1]) / pitch)


def force_jumps(RF: np.ndarray, last: int = 10, factor: float = 10) -> bool:
    """Tell if the axial force in the last frames is far above the rest."""
    force = np.abs(RF[-1])
    if force.size <= last:
        return False
    return bool(force[-last:].max() > factor * force[:-last].max())


def _write(archive: zipfile.ZipFile, name: str, content: bytes) -> None:
    info = zipfile.ZipInfo(name, ZIP_DATE)
    info.external_attr = 0o644 << 16
    archive.writestr(info, content, zipfile.ZIP_DEFLATED)


def build_dataset(run_dir: Path, out_dir: Path, name: str) -> dict:
    """Write ``<name>.zip`` from a run folder and return its counts."""
    data = run_dir / DATA
    inputs, outputs = (
        read_table(data / "input.csv"),
        read_table(data / "output.csv"),
    )
    if not inputs.index.equals(outputs.index):
        raise ValueError("input.csv and output.csv have different rows")
    domain = json.loads((data / "domain.json").read_text())

    outputs = outputs.drop(columns=DROPPED)
    space = domain["output_space"]
    entry = {**space.pop(DROPPED), "to_disk": False}
    on_disk = [c for c in outputs if space[c]["to_disk"]]
    files = [cell for c in on_disk for cell in outputs[c] if cell]

    pitch = inputs["ratio_pitch"].astype(float) * inputs[
        "bottom_diameter"
    ].astype(float)
    compression = pd.Series("", index=outputs.index)
    jumps = 0
    with (
        ThreadPoolExecutor(16) as pool,
        zipfile.ZipFile(out_dir / f"{name}.zip", "w") as archive,
    ):
        solved = outputs.index[outputs["U"] != ""]

        def load(i: int) -> tuple[float, bool]:
            U = np.load(data / outputs.at[i, "U"])
            RF = np.load(data / outputs.at[i, "RF"])
            return max_compression(U, pitch[i]), force_jumps(RF)

        for i, (value, jump) in zip(
            solved, pool.map(load, solved), strict=True
        ):
            compression[i] = repr(value)
            jumps += jump
        outputs["max_compression"] = compression
        outputs["result_status"] = [
            result_status(c, u)
            for c, u in zip(outputs["coilable"], outputs["U"], strict=True)
        ]
        space["max_compression"] = space["result_status"] = entry

        scalars = outputs.drop(columns=on_disk)
        scalars["coilable"] = [
            str(int(float(c))) if c else "" for c in scalars["coilable"]
        ]
        table = inputs.join(scalars).rename_axis("design_id")
        root = f"{name}/{DATA}"
        for path, text in {
            f"{name}/designs.csv": table.to_csv(),
            f"{root}/domain.json": json.dumps(domain, indent=4),
            f"{root}/input.csv": (data / "input.csv").read_text(),
            f"{root}/output.csv": outputs.to_csv(),
            f"{root}/jobs.csv": (data / "jobs.csv").read_text(),
        }.items():
            _write(archive, path, text.encode())
        contents = pool.map(lambda f: (data / f).read_bytes(), files)
        for file, content in zip(files, contents, strict=True):
            _write(archive, f"{root}/{file}", content)

    reached = pd.to_numeric(outputs["max_compression"])
    early = reached < CERTAIN_COMPRESSION
    status = scalars["result_status"].value_counts()
    return {
        "source_run": run_dir.name,
        "designs": len(outputs),
        "result_status": {s: int(status.get(s, 0)) for s in STATUSES},
        "coilable": {
            k or "empty": int(v)
            for k, v in sorted(scalars["coilable"].value_counts().items())
        },
        "filled_cells": {c: int((outputs[c] != "").sum()) for c in outputs},
        "class_1_below_80_percent": int(
            (early & (scalars["coilable"] == "1")).sum()
        ),
        "coilable_below_80_percent": int(early.sum()),
        "force_jumps": jumps,
        "curve_files": len(files),
    }


def build_code(out_dir: Path, tag: str, repo: Path) -> str:
    """Write ``code.zip`` from a git tag and return its commit."""
    subprocess.run(
        ["git", "archive", "--format=zip"]
        + [f"--prefix=abaqus2py-{tag.removeprefix('v')}/"]
        + [f"--output={(out_dir / 'code.zip').resolve()}", tag, *CODE_PATHS],
        cwd=repo,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", f"{tag}^{{commit}}"], cwd=repo, text=True
    ).strip()


def sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def render_card(manifest: dict, template: str) -> str:
    """Fill the counts of the manifest into the dataset card."""
    values = {}
    for name, counts in manifest["datasets"].items():
        p = f"d{name[0]}_"
        cells = counts["filled_cells"]
        classes = counts["coilable"]
        values |= {f"{p}{k}": v for k, v in counts["result_status"].items()}
        values |= {f"{p}class{k}": classes.get(k, 0) for k in "012"}
        values |= {
            f"{p}designs": counts["designs"],
            f"{p}energy": cells["energy"],
            f"{p}coilable": cells["U"],
            f"{p}uncertain": counts["class_1_below_80_percent"],
            f"{p}early": counts["coilable_below_80_percent"],
            f"{p}jumps": counts["force_jumps"],
        }
    return Template(template).substitute(
        {k: f"{v:,}" for k, v in values.items()}
    )


def build(run_3d: Path, run_7d: Path, out_dir: Path, tag: str) -> dict:
    """Write the complete release folder and return the manifest."""
    study = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True)
    manifest = {
        "title": "Simulated buckling and compression of a supercompressible "
        "metamaterial for three- and seven-parameter designs",
        "version": "1.0",
        "doi": "10.5281/zenodo.25559989",
        "licence": {"data": "CC-BY-4.0", "code": "BSD-3-Clause"},
        "datasets": {
            "3d": build_dataset(run_3d, out_dir, "3d"),
            "7d": build_dataset(run_7d, out_dir, "7d"),
        },
        "code": {
            "repository": "https://github.com/bessagroup/abaqus2py",
            "tag": tag,
            "commit": build_code(out_dir, tag, study.parents[1]),
            "doi": "10.5281/zenodo.25598127",
            "f3dasm": "2.4.1",
        },
    }
    card = render_card(manifest, (study / "release_card.md").read_text())
    (out_dir / "README.md").write_text(card)
    names = ("3d.zip", "7d.zip", "code.zip", "README.md")
    manifest["files"] = {
        n: {
            "bytes": (out_dir / n).stat().st_size,
            "sha256": sha256(out_dir / n),
        }
        for n in names
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    (out_dir / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(out_dir / n)}  {n}\n"
            for n in sorted([*names, "MANIFEST.json"])
        )
    )
    for path in out_dir.iterdir():
        path.chmod(0o644)
    return manifest


def private_strings(out_dir: Path) -> dict[str, list[str]]:
    """Find private paths, host names and the user name, per file.

    Files inside the archives are searched too.
    """
    hits = {}
    user = getpass.getuser()

    def search(name: str, content: bytes) -> None:
        found = sorted({m.decode() for m in PRIVATE.findall(content)})
        if user.encode() in content:
            found.append(user)
        if found:
            hits[name] = found

    for path in sorted(out_dir.iterdir()):
        if path.suffix != ".zip":
            search(path.name, path.read_bytes())
            continue
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                search(info.filename, archive.read(info))
    return hits


def compare(run_dir: Path, data_dir: Path) -> dict:
    """Compare an unpacked dataset with its run folder, through f3dasm."""
    from f3dasm import ExperimentData

    old = ExperimentData.from_file(run_dir).to_pandas()
    released = ExperimentData.from_file(data_dir)
    new = released.to_pandas()
    pd.testing.assert_frame_equal(old[0], new[0])
    added = ["max_compression", "result_status"]
    pd.testing.assert_frame_equal(
        old[1].drop(columns=DROPPED), new[1].drop(columns=added)
    )

    outputs = read_table(run_dir / DATA / "output.csv")
    folders = [c for c in outputs if (run_dir / DATA / c).is_dir()]
    files = [f for c in folders for f in outputs[c] if f]

    def same(file: str) -> bool:
        paths = (run_dir / DATA / file, data_dir / DATA / file)
        return paths[0].read_bytes() == paths[1].read_bytes()

    with ThreadPoolExecutor(16) as pool:
        different = [
            f
            for f, ok in zip(files, pool.map(same, files), strict=True)
            if not ok
        ]
    if different:
        raise ValueError(f"curves differ from the run: {different[:5]}")
    unpacked = sum(len(list((data_dir / DATA / c).iterdir())) for c in folders)
    if unpacked != len(files):
        raise ValueError("the archive holds curves that no row names")
    return {
        "rows": len(released),
        "coilable": new[1]["coilable"].value_counts(dropna=False).to_dict(),
        "result_status": new[1]["result_status"].value_counts().to_dict(),
        "identical_curve_files": len(files),
    }


def check(run_3d: Path, run_7d: Path, out_dir: Path) -> None:
    """Run every check on a finished release folder and print the results."""
    for line in (out_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if sha256(out_dir / name) != digest:
            raise ValueError(f"wrong checksum: {name}")
    print("checksums: ok")
    for name, run_dir in {"3d": run_3d, "7d": run_7d}.items():
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(out_dir / f"{name}.zip") as archive:
                archive.extractall(folder)
            print(name, compare(run_dir, Path(folder) / name))
    hits = private_strings(out_dir)
    print("private strings:", json.dumps(hits, indent=2))
    if any(not name.startswith("abaqus2py-") for name in hits):
        raise ValueError("private strings outside the code snapshot")


def main() -> None:
    """Parse arguments and run ``build`` or ``check``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("run_3d", type=Path)
    parser.add_argument("run_7d", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--tag", default="v1.3.0")
    args = parser.parse_args()
    if args.command == "build":
        manifest = build(args.run_3d, args.run_7d, args.out_dir, args.tag)
        print(json.dumps(manifest, indent=2))
    else:
        check(args.run_3d, args.run_7d, args.out_dir)


if __name__ == "__main__":
    main()
