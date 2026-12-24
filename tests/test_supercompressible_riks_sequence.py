"""Tests for the sequence of Riks solver configurations of the 3D study.

No ABAQUS: a fake simulator writes the results that each configuration gives.
"""

import pickle
from pathlib import Path

import numpy as np
import pytest
from f3dasm import ExperimentSample
from hydra import compose, initialize_config_dir

from main import RiksSequenceSimulator, build_pipeline

STUDY = (
    Path(__file__).parent.parent
    / "studies"
    / "fragile_becomes_supercompressible"
)
PITCH = 50.0


class FakeInner:
    """Stand-in for AbaqusSimulator; ``outcomes`` maps name to result."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.working_directory = None
        self.solvers = []

    def run(self, simulation_parameters, **kwargs):
        solver = simulation_parameters["riks_solver"]
        self.solvers.append(solver)
        outcome = self.outcomes[solver["key"]]
        directory = self.working_directory / simulation_parameters["name"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "which").write_text(solver["key"])
        if isinstance(outcome, Exception):
            raise outcome
        compression, strain = outcome
        results = {"U": np.array([[0, 0], [0, 0], [0, -compression * PITCH]])}
        if strain is not None:
            results["E_max"] = strain
        with open(directory / "results.pkl", "wb") as f:
            pickle.dump(results, f)


def run(tmp_path, outcomes, coilable=1):
    sim = RiksSequenceSimulator(
        configurations=[{"name": k, "key": k} for k in outcomes],
        max_strain=0.02,
        min_compression=0.8,
        subdir="riks",
        gate_key="coilable",
        py_file="x.py",
    )
    sim.simulator = FakeInner(outcomes)
    sample = ExperimentSample(
        _input_data={"ratio_pitch": 0.5, "bottom_diameter": 100.0},
        _output_data={"coilable": coilable},
        project_dir=tmp_path,
    )
    return sim, sim.execute(sample, id=7)


def which(path):
    return (path / "which").read_text()


@pytest.mark.parametrize("first", [(0.85, 0.01), (0.1, 0.03)])
def test_certain_design_runs_once(tmp_path, first):
    sim, sample = run(tmp_path, {"a": first, "b": (1.0, 0.01)})
    assert len(sim.simulator.solvers) == 1
    assert sample.to_dict()["riks_configuration"] == "a"
    assert which(tmp_path / "riks" / "7") == "a"
    assert not (tmp_path / "riks_attempts").exists()


def test_uncertain_design_moves_to_the_next_configuration(tmp_path):
    sim, sample = run(
        tmp_path, {"a": (0.1, 0.01), "b": (0.9, 0.015), "c": (1.0, 0.03)}
    )
    out = sample.to_dict()
    assert [s["key"] for s in sim.simulator.solvers] == ["a", "b"]
    assert out["riks_configuration"] == "b"
    assert out["E_max"] == 0.015
    assert which(tmp_path / "riks" / "7") == "b"
    assert which(tmp_path / "riks_attempts" / "7" / "a") == "a"


def test_no_certain_result_keeps_the_largest_compression(tmp_path):
    _, sample = run(
        tmp_path, {"a": (0.1, 0.01), "b": (0.5, 0.015), "c": (0.3, 0.01)}
    )
    assert sample.to_dict()["riks_configuration"] == "b"
    assert which(tmp_path / "riks" / "7") == "b"
    assert which(tmp_path / "riks_attempts" / "7" / "c") == "c"


def test_a_failed_attempt_does_not_lose_the_earlier_result(tmp_path):
    _, sample = run(tmp_path, {"a": (0.1, 0.01), "b": TimeoutError("stalled")})
    assert sample.to_dict()["riks_configuration"] == "a"
    assert which(tmp_path / "riks" / "7") == "a"


def test_a_failed_first_attempt_continues(tmp_path):
    _, sample = run(tmp_path, {"a": RuntimeError("solver"), "b": (0.9, 0.01)})
    assert sample.to_dict()["riks_configuration"] == "b"
    assert which(tmp_path / "riks" / "7") == "b"


def test_error_when_every_configuration_fails(tmp_path):
    with pytest.raises(TimeoutError):
        run(tmp_path, {"a": RuntimeError("1"), "b": TimeoutError("2")})


def test_single_configuration_without_strain_runs_once(tmp_path):
    """The 7D problem: no strain output and one configuration."""
    sim, sample = run(tmp_path, {"standard": (0.1, None)})
    assert len(sim.simulator.solvers) == 1
    assert "E_max" not in sample.to_dict()


def test_closed_gate_runs_nothing(tmp_path):
    sim, sample = run(tmp_path, {"a": (1.0, 0.01)}, coilable=0)
    assert sim.simulator.solvers == []
    assert "riks_configuration" not in sample.to_dict()


def test_duplicate_names_are_refused():
    with pytest.raises(ValueError, match="unique"):
        RiksSequenceSimulator(
            configurations=[{"name": "a"}, {"name": "a"}],
            max_strain=0.02,
            min_compression=0.8,
            subdir="riks",
            py_file="x.py",
        )


@pytest.mark.parametrize(
    ("overrides", "names"),
    [
        ([], ["standard"]),
        (
            ["riks_solver=sequence"],
            [
                "standard",
                "no_extrapolation",
                "no_extrapolation_small_steps",
                "unsymmetric",
                "small_steps",
            ],
        ),
    ],
)
def test_pipeline_reads_the_configurations(overrides, names):
    with initialize_config_dir(str(STUDY), version_base=None):
        config = compose(
            "config", overrides=[*overrides, "scripts_dir=/scripts"]
        )
    # The Slurm resources need a newer f3dasm than the release on PyPI. This
    # test reads the solver configurations only.
    config.array.lin_buckle = {}
    config.array.riks = {}
    steps = {s.name: s.block for s in build_pipeline(config).steps}
    riks = steps["riks"]
    assert [c["name"] for c in riks.configurations] == names
    # The first configuration has no overrides: it is the July 2026 solver.
    assert riks.configurations[0] == {"name": "standard"}
