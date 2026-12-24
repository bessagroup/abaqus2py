"""fragile_becomes_supercompressible pipeline (f3dasm Pipeline API).

Reproduces the Bessa et al. (2019) supercompressible metamaterial study as a
two-stage ABAQUS workflow -- a linear buckling analysis followed by a Riks
analysis -- expressed as an :class:`f3dasm.Pipeline`. The pipeline runs
locally or on a SLURM cluster; f3dasm owns all array-job submission,
dependency handling, and synchronization, so the legacy ``hpc.jobid``
coordination (head-node pre-processing, worker ``sleep``/retry loops,
``mode``-dispatched ``simulator.call``) is no longer needed.

Pipeline steps
--------------
1. ``create``     -- build/sample the ExperimentData and store it.
2. ``lin_buckle`` -- run the linear buckling simulation per design (parallel).
3. ``reset``      -- collect the buckling results, then re-open every job so
                     the Riks stage fans out over all designs again.
4. ``riks``       -- run the Riks analysis per design (parallel); the Riks
                     pre-processing consumes the buckling odb from each
                     design's ``lin_buckle/`` sub-directory. Only coilable
                     designs are simulated: samples whose buckling stage
                     produced ``coilable = 0`` (or no result at all) are
                     skipped and keep empty Riks outputs. A design whose
                     class is still uncertain runs again with the next
                     solver configuration (see ``RiksSequenceSimulator``).
5. ``post``       -- collect the Riks results into the ExperimentData.
6. ``get_results`` -- re-open every job and derive the scalar quantities
                     of interest (``sigma_crit``, ``energy`` and the
                     3-class ``coilable`` label) from the collected raw
                     fields; pure NumPy/SciPy, run as a sequential
                     sweep (see ``post_processing.py``).
"""

#                                                                       Modules
# =============================================================================

# Standard
import logging
import shutil
from pathlib import Path
from typing import Optional

# Third-party
import hydra
import numpy as np
import pandas as pd
from f3dasm import (
    Block,
    CollectArrayResults,
    ExperimentData,
    ExperimentSample,
    Pipeline,
    SlurmCluster,
    SlurmResources,
    Step,
    create_sampler,
)
from f3dasm.design import Domain
from omegaconf import DictConfig, OmegaConf
from post_processing import SupercompressiblePostProcessor

# Local
from abaqus2py import F3DASMAbaqusSimulator

f3dasm_logger = logging.getLogger("f3dasm")
logger = logging.getLogger("abaqus2py")

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================
#
# =============================================================================


#                                                         Custom sampler method
# =============================================================================


def log_normal_sampler(
    domain: Domain,
    n_samples: int,
    mean: float,
    sigma: float,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Sampler function for a lognormal distribution.

    Parameters
    ----------
    domain
        Domain object whose names label the sampled columns.
    n_samples
        Number of samples to generate.
    mean
        Mean of the lognormal distribution.
    sigma
        Standard deviation of the lognormal distribution.
    seed
        Seed for the random number generator.

    Returns
    -------
    DataFrame
        pandas DataFrame with the samples.
    """
    rng = np.random.default_rng(seed)
    sampled_imperfections = rng.lognormal(
        mean=mean, sigma=sigma, size=n_samples
    )
    return pd.DataFrame(sampled_imperfections, columns=domain.input_names)


#                                                               Pipeline blocks
# =============================================================================


def _gate_is_open(value) -> bool:
    """Return whether a gate output allows a stage to run.

    ``None`` (column missing), NaN (upstream stage failed, so the sample has
    no value) and falsy values (``0``, ``0.0``, ``False``) all close the
    gate; anything else opens it.
    """
    if value is None:
        return False
    try:
        if np.isnan(value):
            return False
    except TypeError:
        pass
    return bool(value)


class StagedAbaqusSimulator(F3DASMAbaqusSimulator):
    """:class:`F3DASMAbaqusSimulator` that writes into a per-run sub-directory.

    The stock adapter takes a fixed ``working_directory`` at construction
    time. Inside a :class:`~f3dasm.Pipeline` the run directory is only known
    at execution time, so this thin subclass resolves the working directory
    against ``experiment_sample.project_dir`` (set by the executor) just
    before each simulation. This keeps ``abaqus2py`` itself decoupled from the
    pipeline machinery while landing the ``lin_buckle/`` and ``riks/`` result
    trees under the pipeline's job directory in both local and SLURM modes.

    A stage can be gated on an upstream result: with ``gate_key`` set, the
    simulation only runs when that key in the sample's data is present,
    non-NaN and truthy; otherwise the sample is returned untouched (the job
    is marked finished with empty outputs for this stage). This both skips
    physically meaningless runs (a Riks analysis of a non-coilable design)
    and stops upstream failures from cascading into confusing downstream
    errors (a sample whose buckling stage failed has no ``coilable`` value,
    so the gate stays closed).

    Parameters
    ----------
    subdir : str
        Sub-directory of ``experiment_sample.project_dir`` to run in
        (``"lin_buckle"`` or ``"riks"``).
    gate_key : str, optional
        Name of a scalar in the sample's data that must be present, non-NaN
        and truthy for the simulation to run. ``None`` (default) always runs.
    **kwargs
        Forwarded verbatim to :class:`F3DASMAbaqusSimulator`.

    Attributes
    ----------
    subdir : str
        The per-stage sub-directory name.
    gate_key : str or None
        The gating key, or None when the stage is ungated.
    """

    def __init__(self, subdir: str, gate_key: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.subdir = subdir
        self.gate_key = gate_key

    def execute(
        self,
        experiment_sample: ExperimentSample,
        id: Optional[int] = None,
        **kwargs,
    ) -> ExperimentSample:
        """Point the simulator at ``project_dir/subdir`` and run.

        When ``gate_key`` is set and the sample's value for it is missing,
        NaN or falsy, the simulation is skipped and the sample is returned
        unchanged.

        Parameters
        ----------
        experiment_sample : ExperimentSample
            The sample to simulate; its ``project_dir`` anchors the working
            directory.
        id : int, optional
            Job index forwarded by f3dasm when called with ``pass_id=True``.
        **kwargs
            Additional simulation parameters.

        Returns
        -------
        ExperimentSample
            The sample with its simulation outputs stored, or the untouched
            sample when the gate is closed.
        """
        if self.gate_key is not None and not _gate_is_open(
            experiment_sample.to_dict().get(self.gate_key)
        ):
            return experiment_sample

        self._run_in(Path(experiment_sample.project_dir) / self.subdir)
        return super().execute(experiment_sample, id=id, **kwargs)

    def _run_in(self, working_directory: Path) -> None:
        """Create ``working_directory`` and point the simulator at it."""
        working_directory.mkdir(parents=True, exist_ok=True)
        self.simulator.working_directory = working_directory


class RiksSequenceSimulator(StagedAbaqusSimulator):
    """Riks analysis that tries solver configurations until the class is sure.

    A Riks analysis can stop early. The largest material strain is then only
    a lower bound, and a design in class 1 can belong in class 2. The class
    is certain when the strain exceeds ``max_strain`` (class 2), or when the
    analysis reaches ``min_compression`` (class 1). While neither is true,
    the design runs again with the next configuration.

    The first certain result is kept. If no result is certain, the one that
    reaches the largest compression is kept. Its files are in
    ``subdir/<id>``, and the files of the other attempts are in
    ``<subdir>_attempts/<id>/<configuration name>``. The output
    ``riks_configuration`` names the configuration of the kept result.

    Parameters
    ----------
    configurations : list of dict
        Solver configurations in the order in which they are tried. Each has
        a unique ``name``; the other keys go to the Riks pre-processing
        script as ``riks_solver``.
    max_strain : float
        Material strain above which a design is in class 2.
    min_compression : float
        Compression, as a fraction of the pitch, from which a class 1 label
        is certain.
    **kwargs
        Forwarded verbatim to :class:`StagedAbaqusSimulator`.
    """

    def __init__(
        self,
        configurations: list[dict],
        max_strain: float,
        min_compression: float,
        **kwargs,
    ):
        super().__init__(**kwargs)
        names = [c["name"] for c in configurations]
        if not names or len(set(names)) != len(names):
            raise ValueError(
                f"Give at least one configuration, with unique names: {names}"
            )
        self.configurations = configurations
        self.max_strain = float(max_strain)
        self.min_compression = float(min_compression)

    def execute(
        self,
        experiment_sample: ExperimentSample,
        id: Optional[int] = None,
        **kwargs,
    ) -> ExperimentSample:
        """Run the configurations in order and store the kept result.

        Parameters
        ----------
        experiment_sample : ExperimentSample
            The sample to simulate.
        id : int, optional
            Job index forwarded by f3dasm when called with ``pass_id=True``.
        **kwargs
            Additional simulation parameters.

        Returns
        -------
        ExperimentSample
            The sample with the kept result, or the untouched sample when
            the gate is closed.

        Raises
        ------
        Exception
            The last error, when no configuration gives a result.
        """
        design = experiment_sample.to_dict()
        if self.gate_key is not None and not _gate_is_open(
            design.get(self.gate_key)
        ):
            return experiment_sample

        pitch = design["ratio_pitch"] * design["bottom_diameter"]
        final_dir = Path(experiment_sample.project_dir) / self.subdir
        attempts_dir = final_dir.with_name(f"{self.subdir}_attempts") / str(id)

        best = None  # (compression, configuration name, results)
        last_error = None
        for i, configuration in enumerate(self.configurations):
            solver = dict(configuration)
            name = solver.pop("name")
            # The first attempt runs in its final place, so a design that
            # needs only one attempt has no attempts folder.
            self._run_in(final_dir if i == 0 else attempts_dir)
            try:
                results = self.simulate(
                    experiment_sample,
                    id=id,
                    **{
                        **kwargs,
                        "name": str(id) if i == 0 else name,
                        "riks_solver": solver,
                    },
                )
            except Exception as error:
                if len(self.configurations) == 1:
                    raise
                logger.warning(
                    "Design %s: configuration %s failed: %s", id, name, error
                )
                last_error = error
                continue
            compression = float(np.max(np.abs(results["U"][-1]))) / pitch
            certain = (
                results.get("E_max", 0.0) > self.max_strain
                or compression >= self.min_compression
            )
            if certain or best is None or compression > best[0]:
                best = (compression, name, results)
            if certain:
                break

        if best is None:
            raise last_error

        _, name, results = best
        first = self.configurations[0]["name"]
        if name != first:
            replaced = attempts_dir / first
            shutil.rmtree(replaced, ignore_errors=True)
            (final_dir / str(id)).rename(replaced)
            (attempts_dir / name).rename(final_dir / str(id))
        return self.store_results(
            experiment_sample, {**results, "riks_configuration": name}
        )


class MarkAllOpen(Block):
    """Re-open every job so the next DataGenerator visits all designs.

    Every :class:`~f3dasm.DataGenerator` evaluation mode pulls work from
    the pool of *open* jobs (a ``parallel`` :class:`~f3dasm.Step` also
    derives its array size from it). After a stage finishes, all jobs
    are ``finished``; this block resets them to ``open`` before the next
    stage that needs them -- the Riks simulator in the ``reset`` step
    and the scalar post-processor in the ``get_results`` step. It
    replaces the legacy inline ``data.mark_all("open")`` call.
    """

    def call(self, data: ExperimentData, **kwargs) -> ExperimentData:
        """Mark all experiments ``open`` and return the updated data.

        Parameters
        ----------
        data : ExperimentData
            The experiment data whose jobs are re-opened.
        **kwargs : dict
            Unused.

        Returns
        -------
        ExperimentData
            A copy with every job marked ``open``.
        """
        return data.mark_all("open")


#                                                          Pipeline definition
# =============================================================================


def create_experimentdata(project_dir: Path, config: DictConfig) -> None:
    """Build the initial ExperimentData and store it under ``project_dir``.

    Two input modes are supported through ``config.experimentdata``:

    * ``from_file`` -- load a pre-existing ExperimentData directory (the
      default, see ``example_design/``).
    * ``from_sampling`` -- sample the design domain (``config.domain``) with
      the requested f3dasm sampler, then join a lognormally sampled
      imperfection column (see :func:`log_normal_sampler`).

    Parameters
    ----------
    project_dir : Path
        Directory in which the ExperimentData is stored. When invoked from a
        :class:`~f3dasm.Step`, f3dasm passes the resolved run directory.
    config : DictConfig
        Hydra config with ``.experimentdata``, ``.domain`` and
        ``.imperfection`` groups.
    """
    if "from_sampling" in config.experimentdata:
        sampling = config.experimentdata.from_sampling

        domain = Domain.from_yaml(config.domain)
        experimentdata = ExperimentData(domain=domain)
        sampler = create_sampler(sampling.sampler, seed=sampling.seed)
        experimentdata = sampler.call(
            data=experimentdata, n_samples=sampling.n_samples
        )

        # Overlay lognormally distributed imperfections onto the designs.
        domain_imperfections = Domain.from_yaml(config.imperfection.domain)
        sampled_df = log_normal_sampler(
            domain=domain_imperfections,
            n_samples=len(experimentdata),
            mean=config.imperfection.mean,
            sigma=config.imperfection.sigma,
            seed=sampling.seed,
        )
        imperfections = ExperimentData(
            domain=domain_imperfections,
            input_data=sampled_df,
        )
        experimentdata = experimentdata.join(imperfections)
    else:
        experimentdata = ExperimentData.from_yaml(config.experimentdata)

    experimentdata.store(project_dir)


def build_pipeline(config: DictConfig) -> Pipeline:
    """Construct the two-stage supercompressible pipeline.

    Parameters
    ----------
    config : DictConfig
        Hydra configuration, including the ABAQUS script paths under
        ``config.scripts``.

    Returns
    -------
    Pipeline
        The configured six-step pipeline.
    """
    # max_waiting_time only guards against runaway jobs and is sized to the
    # stage's SLURM walltime; max_stall_time is what catches dead jobs (a
    # healthy solve updates its .msg/.sta every increment, i.e. every few
    # seconds). Do NOT size max_waiting_time to the expected solve time: the
    # 1782918718 run capped the Riks wait at 120 s while healthy solves took
    # 15-119 s (median 43 s), which killed the slowest ~13% of the designs
    # mid-solve.
    simulator_lin_buckle = StagedAbaqusSimulator(
        subdir="lin_buckle",
        py_file=config.scripts.lin_buckle_pre,
        post_py_file=config.scripts.lin_buckle_post,
        # A slow eigenvalue solve takes minutes and writes its .msg in blocks,
        # with 48 s of silence measured between two blocks.
        max_waiting_time=1800,
        max_stall_time=300,
    )
    simulator_riks = RiksSequenceSimulator(
        configurations=OmegaConf.to_container(
            config.riks_solver.configurations, resolve=True
        ),
        max_strain=config.get_results.max_strain,
        min_compression=config.riks_solver.min_compression,
        subdir="riks",
        py_file=config.scripts.riks_pre,
        post_py_file=config.scripts.riks_post,
        max_waiting_time=3600,
        max_stall_time=120,
        # A Riks analysis is only meaningful for coilable designs; the gate
        # also skips samples whose buckling stage failed (coilable is NaN).
        gate_key="coilable",
    )
    post_processor = SupercompressiblePostProcessor(
        max_strain=config.get_results.max_strain,
        additional_strain_thresh=config.get_results.additional_strain_thresh,
        n_interpolation=config.get_results.n_interpolation,
    )

    return Pipeline(
        name="fragile_becomes_supercompressible",
        steps=[
            Step(
                name="create",
                block=create_experimentdata,
                resources=SlurmResources(
                    time="00:10:00", mem="2G", cpus_per_task=1
                ),
                kwargs={"config": config},
            ),
            Step(
                name="lin_buckle",
                block=simulator_lin_buckle,
                dependency="afterok",
                parallel=True,
                # Two license pools of Brown limit `max_concurrent`, see the
                # `array` section of config.yaml.
                resources=SlurmResources(
                    cpus_per_task=1, **config.array.lin_buckle
                ),
                kwargs={"pass_id": True},
            ),
            Step(
                name="reset",
                block=CollectArrayResults(cleanup=True) >> MarkAllOpen(),
                dependency="afterany",
                resources=SlurmResources(
                    time="00:10:00", mem="2G", cpus_per_task=1
                ),
            ),
            Step(
                name="riks",
                block=simulator_riks,
                dependency="afterok",
                parallel=True,
                resources=SlurmResources(cpus_per_task=1, **config.array.riks),
                kwargs={"pass_id": True},
            ),
            Step(
                name="post",
                block=CollectArrayResults(cleanup=True),
                dependency="afterany",
                resources=SlurmResources(
                    time="00:10:00", mem="2G", cpus_per_task=1
                ),
            ),
            Step(
                name="get_results",
                # A DataGenerator only visits open jobs, and after the
                # collect step every job is finished -- re-open them
                # first, as in the reset step. The chained DataGenerator
                # then runs sequentially in-process (mode default): the
                # sweep is pure NumPy/SciPy, so no SLURM array is needed.
                block=MarkAllOpen() >> post_processor,
                dependency="afterok",
                resources=SlurmResources(
                    time="00:20:00", mem="4G", cpus_per_task=1
                ),
            ),
        ],
    )


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(config: DictConfig) -> None:
    """Build and run the pipeline.

    Parameters
    ----------
    config
        Configuration parameters defined in ``config.yaml``.
    """
    f3dasm_logger.setLevel(config.log_level)

    pipeline = build_pipeline(config)

    cluster = (
        SlurmCluster.from_yaml(config.cluster)
        if config.cluster.enabled
        else None
    )
    rootdir = Path(config.rootdir) if config.rootdir else None

    pipeline.run(mode=config.mode, cluster=cluster, rootdir=rootdir)


if __name__ == "__main__":
    main()
