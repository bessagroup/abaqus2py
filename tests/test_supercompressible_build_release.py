"""Tests for the release folder of the supercompressible dataset.

No ABAQUS or real run data: a small run on disk stands in for both runs.
"""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from build_release import (
    build_dataset,
    compare,
    force_jumps,
    max_compression,
    private_strings,
    render_card,
    result_status,
)
from rerun_failed import __file__ as study_file


def entry(to_disk):
    return {
        "type": "object",
        "to_disk": to_disk,
        "store_function": None,
        "load_function": None,
        "load_kwargs": None,
    }


@pytest.fixture
def run_dir(tmp_path):
    """Run with one design per status, a backup table and a stray curve."""
    data = tmp_path / "run" / "experiment_data"
    constant = {**entry(False), "type": "constant", "value": 100.0}
    ratio = {
        **entry(False),
        "type": "float",
        "lower_bound": 0.0,
        "upper_bound": 2.0,
        "log": False,
    }
    for name in ("U", "RF"):
        (data / name).mkdir(parents=True)
    index = range(4)
    pd.DataFrame(
        {"ratio_pitch": [0.5, 0.5, 1.0, 1.0], "bottom_diameter": 100.0}
    ).to_csv(data / "input.csv")
    pd.DataFrame(
        {
            "coilable": ["1.0", "0.0", "", "1.0"],
            "lin_buckle_odb": ["/oscar/scratch/me/0/a.odb"] * 4,
            "sigma_crit": ["28.55621650932023", "3.0", "", "5.0"],
            "U": ["U/0.npy", "", "", ""],
            "RF": ["RF/0.npy", "", "", ""],
            "energy": ["1.5", "", "", ""],
        }
    ).to_csv(data / "output.csv")
    (data / "output.csv.bak-1").write_text("/oscar/scratch/me")
    pd.Series(["FINISHED"] * 4, index=index, name="0").to_csv(
        data / "jobs.csv"
    )
    np.save(data / "U" / "0.npy", np.array([[0, 0], [0, 0], [0, -20.0]]))
    np.save(data / "RF" / "0.npy", np.ones((3, 2)))
    np.save(data / "U" / "9.npy", np.ones(3))
    outputs = {
        "coilable": False,
        "lin_buckle_odb": False,
        "sigma_crit": False,
        "U": True,
        "RF": True,
        "energy": False,
    }
    (data / "domain.json").write_text(
        json.dumps(
            {
                "input_space": {
                    "ratio_pitch": ratio,
                    "bottom_diameter": constant,
                },
                "output_space": {k: entry(v) for k, v in outputs.items()},
            }
        )
    )
    return tmp_path / "run"


@pytest.mark.parametrize(
    "coilable, displacement, expected",
    [
        ("", "", "buckling_failed"),
        ("0.0", "", "not_coilable"),
        ("0", "", "not_coilable"),
        ("1.0", "", "riks_failed"),
        ("2", "U/1.npy", "complete"),
    ],
)
def test_result_status(coilable, displacement, expected):
    assert result_status(coilable, displacement) == expected


def test_max_compression_ignores_stretching():
    U = np.array([[0, 0, 0], [0, 0, 0], [0, -40.0, 9000.0]])
    assert max_compression(U, pitch=50.0) == pytest.approx(0.8)


def test_force_jumps():
    force = np.ones((3, 30))
    assert not force_jumps(force)
    force[-1, -2] = -11.0
    assert force_jumps(force)
    assert not force_jumps(force[:, -5:])


def test_dataset_keeps_all_rows_and_drops_private_content(run_dir, tmp_path):
    out = tmp_path / "release"
    out.mkdir()
    counts = build_dataset(run_dir, out, "3d")

    assert counts["designs"] == 4
    assert set(counts["result_status"].values()) == {1}
    assert counts["class_1_below_80_percent"] == 1
    assert private_strings(out) == {}

    with zipfile.ZipFile(out / "3d.zip") as archive:
        names = archive.namelist()
        archive.extractall(tmp_path / "unpacked")
    assert not any("bak" in n or "9.npy" in n for n in names)

    unpacked = tmp_path / "unpacked" / "3d"
    result = compare(run_dir, unpacked)
    assert result["rows"] == 4
    assert result["identical_curve_files"] == 2

    table = pd.read_csv(unpacked / "designs.csv", index_col="design_id")
    assert table.loc[0, "max_compression"] == pytest.approx(0.4)
    assert table["max_compression"].isna().sum() == 3
    assert "U" not in table
    text = (unpacked / "experiment_data" / "output.csv").read_text()
    assert "28.55621650932023" in text
    domain = json.loads(
        (unpacked / "experiment_data" / "domain.json").read_text()
    )
    assert "lin_buckle_odb" not in domain["output_space"]
    assert "result_status" in domain["output_space"]


def test_private_strings_are_found_inside_archives(tmp_path, monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "jdoe42")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr(
            "x.txt", "run at /oscar/scratch/me/run on node1831 by jdoe42"
        )
    assert private_strings(tmp_path) == {
        "x.txt": ["/oscar/scratch/me/run", "node1831", "jdoe42"]
    }


def test_card_has_no_open_placeholder(run_dir, tmp_path):
    counts = build_dataset(run_dir, tmp_path, "3d")
    template = study_file.replace("rerun_failed.py", "release_card.md")
    with open(template) as file:
        card = render_card(
            {"datasets": {"3d": counts, "7d": counts}}, file.read()
        )
    assert "$" not in card
