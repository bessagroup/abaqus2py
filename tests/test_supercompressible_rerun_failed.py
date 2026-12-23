"""Tests for the selection and the merge of failed supercompressible designs.

No ABAQUS or real run data: a small run on disk stands in for the 7D run.
"""

import json

import numpy as np
import pandas as pd
import pytest
from f3dasm import ExperimentData

from rerun_failed import merge, select

FLOAT = {
    "type": "float",
    "to_disk": False,
    "store_function": None,
    "load_function": None,
    "load_kwargs": None,
    "lower_bound": 0.0,
    "upper_bound": 1.0,
    "log": False,
}


@pytest.fixture
def run_dir(tmp_path):
    """Run of 5 designs, in which designs 1 and 3 have no result."""
    run = tmp_path / "run"
    data = run / "experiment_data"
    (data / "loads").mkdir(parents=True)
    pd.DataFrame(
        {
            "ratio_pitch": [0.1, 0.2, 0.3, 0.4, 0.5],
            "imperfection": [0.01, 0.02, 0.03, 0.04, 0.05],
        }
    ).to_csv(data / "input.csv")
    for i in (0, 2, 4):
        np.save(data / "loads" / f"{i}.npy", np.array([float(i)]))
    pd.DataFrame(
        {
            "loads": ["loads/0.npy", "", "loads/2.npy", "", "loads/4.npy"],
            "coilable": ["1.0", "", "0.0", "", "1.0"],
            "sigma_crit": ["28.55621650932023", "", "3.0", "", "5.0"],
        }
    ).to_csv(data / "output.csv")
    pd.Series(["FINISHED"] * 5, name="0").to_csv(data / "jobs.csv")
    (data / "domain.json").write_text(
        json.dumps(
            {
                "input_space": {"ratio_pitch": FLOAT, "imperfection": FLOAT},
                "output_space": {},
            }
        )
    )
    return run


def finish(rerun, solved):
    """Write outputs for the given rows of a selected ExperimentData."""
    data = rerun / "experiment_data"
    n = len(pd.read_csv(data / "input.csv"))
    (data / "loads").mkdir()
    out = pd.DataFrame("", index=range(n), columns=["loads", "coilable"])
    for row in solved:
        np.save(data / "loads" / f"{row}.npy", np.array([100.0 + row]))
        out.loc[row] = [f"loads/{row}.npy", "1.0"]
    out.to_csv(data / "output.csv")


def test_select_takes_only_failed_designs(run_dir, tmp_path):
    assert select(run_dir, tmp_path / "new") == [1, 3]

    data = ExperimentData.from_file(tmp_path / "new")
    assert len(data.select_with_status("open")) == 2
    df_input, df_output = data.to_pandas()
    assert df_input["ratio_pitch"].tolist() == [0.2, 0.4]
    assert df_output.empty


def test_select_refuses_a_design_with_a_result(run_dir, tmp_path):
    with pytest.raises(ValueError, match="have a result"):
        select(run_dir, tmp_path / "new", ids=[1, 2])


def test_merge_puts_results_in_the_row_of_the_design(run_dir, tmp_path):
    rerun, out = tmp_path / "rerun", tmp_path / "merged"
    select(run_dir, rerun)
    finish(rerun, solved=[1])  # design 3; design 1 fails again

    assert merge(run_dir, rerun, out) == 1

    data = out / "experiment_data"
    table = pd.read_csv(
        data / "output.csv", index_col=0, dtype=str, keep_default_na=False
    )
    table.index = table.index.astype(int)  # text index from pandas 3
    assert table["coilable"].tolist() == ["1.0", "", "0.0", "1.0", "1.0"]
    assert table.loc[0, "sigma_crit"] == "28.55621650932023"
    assert table.loc[3, "loads"] == "loads/3.npy"
    assert np.load(data / "loads" / "3.npy")[0] == 101.0
    assert np.load(data / "loads" / "2.npy")[0] == 2.0
    # The first run stays as it was.
    old = pd.read_csv(run_dir / "experiment_data" / "output.csv")
    assert old["coilable"].isna().sum() == 2


def test_merge_refuses_a_wrong_id_table(run_dir, tmp_path):
    rerun = tmp_path / "rerun"
    select(run_dir, rerun)
    finish(rerun, solved=[0, 1])
    pd.Series([3, 1], name="design_id").to_csv(rerun / "design_ids.csv")
    with pytest.raises(ValueError, match="inputs"):
        merge(run_dir, rerun, tmp_path / "merged")
