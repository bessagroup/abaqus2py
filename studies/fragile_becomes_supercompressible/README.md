# Fragile becomes supercompressible

<div style="display: flex;">
    <img src="./img/undeformed.png" style="width: 20%;" alt="Image 1">
    <img src="./img/fifty.png" style="width: 20%;" alt="Image 2">
    <img src="./img/ninety.png" style="width: 20%;" alt="Image 3">
</div>

<br>

This study is based on the work of [Bessa et al. (2019)](https://onlinelibrary.wiley.com/doi/full/10.1002/adma.201904845) and aims to reproduce the results of the paper using the `f3dasm` package.
## Summary

For years, creating new materials has been a time consuming effort that requires significant resources because we have followed a trial-and-error design process. Now, a new paradigm is emerging where machine learning is used to design new materials and structures with unprecedented properties. Using this data-driven process, a new super-compressible meta-material was discovered despite being made of a fragile polymer.

The above figure shows the newly developed meta-material prototype that was designed with the above-mentioned computational data-driven approach and where experiments were used for validation, not discovery. This enabled the design and additive manufacturing of a lightweight, recoverable and super-compressible meta-material achieving more than 90% compressive strain when using a brittle base material that breaks at around 4% strain. Within minutes, the machine learning model was used to optimize designs for different choices of base material, length-scales and manufacturing process. Current results show that super-compressibility is possible for optimized designs reaching stresses on the order of 1 kPa using brittle polymers, or stresses on the order of 20 MPa using carbon like materials.

#### Design of experiments

The supercompressible meta-material is parameterized by 5 geometric parameters and 2 material parameters. The geometry is defined by the top and bottom diameters, $D_1$ and $D_2$, the height $P$ and the cross-section parameters of the vertical longerons: the cross-sectional area $A$, moments of inertial $I_x$ and $I_y$, and torsional constant $J$. The isotropic material is defined by its elastic constants: Young's modulus $E$ and shear modulus $G$.

<center>
<img src="./img/supercompressible_metamaterial.png" alt="drawing" width=60%/>
</center>

<br>

Due to the principle of superposition both the geometric and material parameters can be scaled by one of its dimensions/properties (here $D_1$ and $E$). Therefore, the variables that you will find in the dataset are:

$$
\frac{D_1-D_2}{D_1},\ \frac{P}{D_1},\ \frac{I_x}{D_1^4},\ \frac{I_y}{D_1^4},\ \frac{J}{D_1^4},\ \frac{A}{D_1^2}, \frac{G}{E}
$$

| expression |	parameter name |
| ----------- | --------------- |
| $\frac{D_1-D_2}{D_1}$ |	`ratio_top_diameter`
|$\frac{P}{D_1}$|	`ratio_pitch`
|$\frac{I_x}{D_1^4}$|	`ratio_Ixx`
|$\frac{I_y}{D_1^4}$|	`ratio_Iyy`
|$\frac{J}{D_1^4}$|	`ratio_J`
|$\frac{A}{D_1^2}$|	`ratio_area`
|$\frac{G}{E}$|	`ratio_shear_modulus`

This is a 7-dimensional problem and learning the response surface may require a significant amount of training points[^1]. Therefore, you will also consider a simpler version of the problem in 3 dimensions, defined by constraining the longerons' cross-section to be circular with diameter $d$, and choosing a particular material, leading to the following 3 features:

$$
\frac{d}{D_1}, \frac{D_2-D_1}{D_1},\ \frac{P}{D_1}
$$

| expression |	parameter name |
| ----------- | --------------- |
$\frac{D_1-D_2}{D_1}$|	`ratio_top_diameter`
$\frac{P}{D_1}$	|`ratio_pitch`
$\frac{d}{D_1}$	|`ratio_d`

[^1]: Remember the "curse of dimensionality"!






## Contents of this folder

| File/Folder | Description |
|-------------|-------------|
| `main.py` | `f3dasm` Pipeline script that runs the experiment |
| `post_processing.py` | Scalar `get_results` post-processing (`sigma_crit`, `energy`, 3-class `coilable`) run as the pipeline's final step |
| `sweep_e_max.py` | Standalone `abaqus python` sweep extracting the scalar `E_max` from the retained Riks odbs of a completed run (license-free; run via `sbatch`) |
| `backfill_scalars.py` | Applies the `get_results` step to a run that finished before the step existed (optionally merging a `sweep_e_max.py` CSV), updating the run folder in place |
| `rerun_failed.py` | Selects the designs of a run that have no result, and merges the results of their re-run |
| `build_release.py` | Builds and checks the release folder of the dataset (archives, dataset card, manifest and checksums) |
| `release_card.md` | Template of the README of the dataset release |
| `config.yaml` | Configuration file for the experiment |
| `cluster/` | Hydra config group selecting the execution backend: `local` (in-process), or the `brown` / `brown_mbessa` SLURM configs for Brown's Oscar cluster |
| `riks_solver/` | Hydra config group with the solver configurations of the Riks step: `standard` (one configuration) or `sequence` (for the 3D problem) |
| `run_slurm.sh` | `sbatch` launcher that submits the pipeline to SLURM |
| `README.md` | Explanation of this experiment |
| `img/` | Folder with images used in this file |
| `example_design/` | A single pre-defined design used as the default input |

> A run folder (under `rootdir`, the current directory by default) is created when the experiment has been run for the first time.

This study is built on the `f3dasm` [`Pipeline`](https://f3dasm.readthedocs.io/en/latest/) API. `main.py` defines a six-step pipeline — `create` → `lin_buckle` → `reset` → `riks` → `post` → `get_results` — and `f3dasm` owns all array-job submission, dependency handling and synchronization for both local and SLURM execution. The `lin_buckle` and `riks` simulations are driven by `abaqus2py`'s `F3DASMAbaqusSimulator`.

## Usage

### Before running the experiment

1. Install the `abaqus2py` package (it depends on `f3dasm`). See [here](https://github.com/bessagroup/abaqus2py) for instructions.
2. Edit `config.yaml` to your liking. See [here](#explanation-of-configyaml-parameters) for an explanation of the parameters. In particular, point `scripts_dir` at your ABAQUS pre/post-processing scripts (it defaults to the `scripts/` folder of the `abaqus2py` repo).

### Running the experiment on your local machine

1. Navigate to this folder and run `uv run main.py` (mode defaults to `local`).

### Running the experiment on a SLURM cluster

1. Pick the cluster config that matches your allocation, or edit one to match your cluster (partition, account, and the `env_setup` module loads your ABAQUS install needs). The shipped configs target Brown's Oscar cluster: `cluster/brown.yaml` (general `default` allocation) and `cluster/brown_mbessa.yaml` (the `mbessa-condo` condo allocation); both load the Bessa-group ABAQUS build with `module load abaqus/2024-mbessa-pskx`.
2. Submit with `sbatch run_slurm.sh` (which runs `uv run main.py cluster=brown_mbessa ++mode=slurm ++rootdir=...`), or directly: `uv run main.py cluster=brown ++mode=slurm ++rootdir=/path/to/scratch`.


### Solver configurations of the Riks step

A Riks analysis can stop before the design is fully compressed. Its largest strain is then only a lower bound, so a class 1 label can be wrong. With `riks_solver=sequence`, such a design runs again with the next solver configuration, until its class is certain: the strain exceeds `get_results.max_strain`, or the compression reaches `riks_solver.min_compression`. If no configuration gives a certain class, the result with the largest compression is kept.

```bash
sbatch run_slurm.sh riks_solver=sequence
```

- The output column `riks_configuration` names the configuration of the kept result.
- The files of the kept result are in `riks/<id>`. The files of the other attempts are in `riks_attempts/<id>/<configuration name>`.
- The default is `riks_solver=standard`, which runs each design once. Use it for the 7D problem, because its Riks analysis writes no strain.

### Running the failed designs of a run again

A design failed when its `coilable` cell in `output.csv` is empty. The job status does not show failures.

1. Write the failed designs to a new ExperimentData. The file `design_ids.csv` in that folder gives the design ID of each new row.

   ```bash
   uv run python rerun_failed.py select <run_dir> <select_dir>
   ```

2. Run the pipeline on that ExperimentData.

   ```bash
   sbatch run_slurm.sh '~experimentdata.from_sampling' ++experimentdata.from_file=<select_dir>
   ```

3. When the pipeline ends, copy `design_ids.csv` to the new run folder. Then merge the two runs. The script writes a new folder and does not change the two runs.

   ```bash
   uv run python rerun_failed.py merge <run_dir> <rerun_dir> <merged_dir>
   ```

## Results

Results are stored in a run folder created under `rootdir` (the current
directory by default), named after the pipeline's project-job ID (a Unix
timestamp, e.g. `1717689600`).

The following subdirectories are created:

* `experiment_data`: Contains the input, output, domain and jobs to construct the [`f3dasm.ExperimentData`](https://f3dasm.readthedocs.io/en/latest/rst_doc_files/classes/design/experimentdata.html) object.
* `.hydra`: Contains the `config.yaml` file used to run the experiment.
* `lin_buckle` and `riks`: Contain the ABAQUS simulation results for the linear buckling and Riks analysis, respectively.


The `get_results` step adds the scalar quantities of interest to the output columns of the `ExperimentData`: `sigma_crit` (critical buckling stress, kPa), `energy` (absorbed energy; empty when the Riks curve has no usable post-peak softening branch) and the 3-class `coilable` label (`0` = not coilable, `1` = coilable, `2` = coilable with max material strain above `get_results.max_strain`; the class-2 upgrade needs the `E_max` scalar extracted by the Riks post-processing script).

Lastly, a log file `main.log` is created.

The folder structure is as follows:

```
1717689600/
├── experiment_data/
│   ├── domain.json
│   ├── input.csv
│   ├── output.csv
│   └── jobs.csv
├── lin_buckle/
│   ├── 0/
│   ├── 1/
│   └── 2/
├── riks/
│   ├── 0/
│   ├── 1/
│   └── 2/
├── loads/
│   ├── 0.npy
│   ├── 1.npy
│   └── 2.npy
└── max_disps/
    ├── 0.npy
    ├── 1.npy
    └── 2.npy
```

## Explanation of `config.yaml` parameters

There are two different configurations for this experiment:
 - The full 7-dimensional problem as defined in the paper
- The 3-dimensional problem, defined by constraining the longerons' cross-section to be circular with diameter $d$ and choosing a fixed material.

### Common problem domain

#### young_modulus
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| value | `float`     | Young's modulus value |

#### n_longerons
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| value | `float`     | Number of longerons in the design |

#### bottom_diameter ($D_2$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| value | `float`     | Bottom diameter of the design |

#### ratio_top_diameter ($\frac{D_1-D_2}{D_1}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of top diamater ratio |
| high | `float`     | Upper bound of top diamater ratio |

#### ratio_pitch ($\frac{P}{D_1}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of the pitch ratio |
| high | `float`     | Upper bound of the pitch ratio |

### 3 dimensional problem domain


#### ratio_d ($\frac{d}{D_1}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of longerons cross-section |
| high | `float`     | Upper bound of longerons cross-section |

#### ratio_shear_modulus ($\frac{G}{E}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| value | `float`     | Lower bound of shear modulus ratio |

### 7 dimensional problem domain

#### ratio_area ($\frac{A}{D_1^2}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of the area ratio |
| high | `float`     | Upper bound of the area ratio |

#### ratio_Ixx ($\frac{I_x}{D_1^4}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of the $I_{xx}$ ratio |
| high | `float`     | Upper bound of the $I_{xx}$ ratio |

#### ratio_Iyy ($\frac{I_y}{D_1^4}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of the $I_{yy}$ ratio |
| high | `float`     | Upper bound of the $I_{yy}$ ratio |

#### ratio_J ($\frac{J}{D_1^4}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of the $J$ ratio |
| high | `float`     | Upper bound of the $J$ ratio |

#### ratio_shear_modulus ($\frac{G}{E}$)
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| low | `float`     | Lower bound of shear modulus ratio |
| high | `float`     | Upper bound of shear modulus ratio |


#### circular
| Name       | Type     | Description                |
|------------|----------|----------------------------|
| value | `bool`     | If the design is simplified or not |

...

### Experiment Data
#### from Sampling
| Name         | Type   | Description            |
|--------------|--------|------------------------|
| sampler      | `str` | `f3dasm` sampler name (e.g. `latin`, `random`, `sobol`) |
| seed         | `int`    | Seed value              |
| n_samples    | `int`    | Number of samples       |

When `from_sampling` is set, the design domain is taken from `config.domain` (the selected `3d_domain`/`7d_domain` default) and a lognormal imperfection column is joined on (see [imperfection](#imperfection)). Omit `from_sampling` and set `from_file` instead to load a pre-existing `ExperimentData` directory.

### mode
| Name  | Type   | Description |
|-------|--------|-------------|
| mode  | `str` | Pipeline execution mode: `local` (in-process) or `slurm`. Selected automatically as `slurm` by `run_slurm.sh`. |

### rootdir
| Name    | Type | Description |
|---------|------|-------------|
| rootdir | `str` or `null` | Root directory under which the pipeline creates its run folder. `null` uses the current directory. |

### array

SLURM array settings of the `lin_buckle` and `riks` steps. Each key is passed to `f3dasm.SlurmResources`.

| Name | Type | Description |
|------|------|-------------|
| submission | `str` | `refill`: short orchestrator jobs keep `max_concurrent` tasks in the queue, so one slow design holds only its own slot. `waves`: each array waits for the whole previous array. Do not use `waves` with more than one design per task, because f3dasm can skip designs ([f3dasm #374](https://github.com/bessagroup/f3dasm/issues/374)). |
| refill_interval | `int` | Seconds between two refill jobs. The interval grows up to 8 times this value while no slot is free. |
| max_concurrent | `int` | Maximum number of tasks at the same time. The Abaqus licenses limit it, see the comment in `config.yaml`. |
| max_jobs_per_task | `int` | Number of designs that one task runs, one after the other. |
| mem | `str` | Memory of one task. |
| time | `str` | Time limit of one task. A task that reaches the limit loses the designs that it did not run yet. |

### cluster
The `cluster` config group (`cluster/local.yaml`, `cluster/brown.yaml`, `cluster/brown_mbessa.yaml`) selects the execution backend. When `cluster.enabled` is `true`, the remaining `cluster.*` keys (`partition`, `account`, `runner`, `env_setup`, `env_vars`) are passed to [`f3dasm.SlurmCluster`](https://f3dasm.readthedocs.io/en/latest/) to generate the SLURM scripts. The two Brown configs differ only by `account` (`default` vs `mbessa-condo`) and both load `module load abaqus/2024-mbessa-pskx` via `env_setup`. Select with e.g. `cluster=brown_mbessa`.

### imperfection

| Name         | Type   | Description            |
|--------------|--------|------------------------|
| mean      | `float` | Mean value of lognormal distribution |
| std         | `float`    | Standard deviation value of lognormal distribution |

### get_results

Thresholds of the scalar post-processing step (`post_processing.py`).

| Name         | Type   | Description            |
|--------------|--------|------------------------|
| max_strain      | `float` | Material strain above which a coilable design is upgraded to class 2 (needs the `E_max` scalar from the Riks post-processing) |
| additional_strain_thresh | `float` | Post-peak strain margin required for the energy to be defined |
| n_interpolation | `int` | Number of interpolation points for the energy integral |

### scripts

`scripts_dir` is the base directory of the ABAQUS pre/post-processing scripts; it defaults to the `scripts/` folder of the `abaqus2py` repo (resolved relative to the launch directory). The four `scripts.*` paths below are derived from it — override `scripts_dir` to point elsewhere.

| Name         | Type   | Description            |
|--------------|--------|------------------------|
| lin_buckle_pre      | `str` | Path of the linear buckling pre-processing script |
| lin_buckle_post         | `str`    | Path of the linear buckling post-processing script |
| riks_pre      | `str` | Path of the Riks analysis pre-processing script |
| riks_post         | `str`    | Path of the Riks analysis post-processing script |


### Logging
| Name      | Type | Description     |
|-----------|------|-----------------|
| log_level | `int`  | Log level value ([see `logging` module for more info](https://docs.python.org/3/library/logging.html#logging-levels)) |
