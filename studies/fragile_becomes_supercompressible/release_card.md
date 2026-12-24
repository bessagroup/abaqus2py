# Simulated buckling and compression of a supercompressible metamaterial for three- and seven-parameter designs

This dataset holds finite-element simulations of a mast-like metamaterial
that can coil up under compression. Three slender beams (longerons) connect a
bottom ring and a top ring. Each design has two simulations in Abaqus: a
linear buckling analysis, and a compression analysis after buckling (a Riks
analysis). The dataset gives the design parameters, the buckling loads, the
load and displacement curves, and labels that tell if a design is coilable.

There are two datasets. `3d` has $d3_designs designs with three parameters
and circular longerons of one material. `7d` has $d7_designs designs with
seven parameters, which describe a general cross-section and the shear
modulus of the material.

The study repeats the simulations of Bessa et al. (2019) with new designs.
If you use this dataset, cite that paper too:

> M. A. Bessa, P. Glowacki, M. Houlder. Bayesian machine learning in
> metamaterial design: Fragile becomes supercompressible. Advanced Materials
> 31 (48), 1904845, 2019. https://doi.org/10.1002/adma.201904845

DOI of this dataset: https://doi.org/10.5281/zenodo.25559989

## Licence

The data (`3d.zip`, `7d.zip` and this text) has the Creative Commons
Attribution 4.0 International licence (CC-BY-4.0). The code (`code.zip`) has
the BSD-3-Clause licence.

## Files

| File | Content |
|---|---|
| `3d.zip` | The dataset with three parameters |
| `7d.zip` | The dataset with seven parameters |
| `code.zip` | The study code and the Abaqus scripts |
| `MANIFEST.json` | Source runs, counts and file sizes |
| `SHA256SUMS` | Checksums. `sha256sum -c SHA256SUMS` checks the files |

Each data archive has this layout, here for `3d`:

```
3d/designs.csv                       one row per design, without the curves
3d/experiment_data/input.csv         the design parameters
3d/experiment_data/output.csv        the results, with the paths of the curves
3d/experiment_data/domain.json       the parameter ranges
3d/experiment_data/jobs.csv          the f3dasm job status
3d/experiment_data/<curve>/<id>.npy  one array per design and curve
```

`designs.csv` has all inputs and all scalar results, so you can use it
without other files. `experiment_data` is a folder of the Python package
f3dasm. The Abaqus files are not in the dataset, because they take about 1 TB.
`code.zip` can make them again.

## Load the data

With pandas and NumPy:

```python
import numpy as np
import pandas as pd

designs = pd.read_csv("3d/designs.csv", index_col="design_id")
U = np.load("3d/experiment_data/U/1.npy")
RF = np.load("3d/experiment_data/RF/1.npy")

height = designs.ratio_pitch[1] * designs.bottom_diameter[1]  # mm
area = np.pi * designs.bottom_diameter[1] ** 2 / 4  # mm^2
strain = -U[2] / height
stress = -RF[2] / area * 1e3  # kPa
```

With f3dasm (made and tested with version 2.4.1):

```python
from f3dasm import ExperimentData

data = ExperimentData.from_file("3d")
inputs, outputs = data.to_pandas()
```

## Inputs

D1 is the bottom diameter, D2 the top diameter, P the height, and E and G are
the Young's modulus and the shear modulus of the material.

| Column | Meaning | `3d` | `7d` |
|---|---|---|---|
| `ratio_top_diameter` | (D1 - D2) / D1 | 0 to 0.8 | 0 to 0.8 |
| `ratio_pitch` | P / D1 | 0.25 to 1.5 | 0.25 to 1.5 |
| `ratio_d` | Longeron diameter / D1 | 0.004 to 0.073 | - |
| `ratio_shear_modulus` | G / E | 0.3677 | 0.035 to 0.45 |
| `ratio_area` | Cross-section area / D1^2 | - | 1.17e-5 to 4.1e-3 |
| `ratio_Ixx`, `ratio_Iyy` | Second moments of area / D1^4 | - | 1.128e-11 to 1.4e-6 |
| `ratio_J` | Torsional constant / D1^4 | - | 1.353e-11 to 7.77e-6 |
| `imperfection` | Size of the geometric imperfection | lognormal | lognormal |
| `young_modulus` | E, in MPa | 3500 | 3500 |
| `bottom_diameter` | D1, in mm | 100 | 100 |
| `n_longerons` | Number of longerons | 3 | 3 |
| `circular` | Circular cross-section | True | False |

The parameters with a range come from a Latin hypercube with seed 42. The
logarithm of `imperfection` has a mean of -2.705 and a standard deviation of
0.2936. The compression analysis starts from the first buckling mode as an
imperfection. The mode is scaled by `imperfection` over the largest rotation
of that mode.

## Results

Scalar columns:

| Column | Meaning |
|---|---|
| `result_status` | Why a design has a result or not, see below |
| `coilable` | Class of the design, see below |
| `sigma_crit` | Critical buckling stress, in kPa: the first buckling load over the area of the bottom circle |
| `energy` | Absorbed energy per volume, in kPa: the area under the stress-strain curve from strain 0 to 1 |
| `max_compression` | The largest compression that the compression analysis reached, as a fraction of the height |
| `E_max` | Only `3d`: the largest absolute material strain in the compression analysis |
| `riks_configuration` | Only `3d`: the solver configuration of the compression analysis |

Curves, as NumPy arrays. The Abaqus names are kept:

| Folder | Shape | Meaning |
|---|---|---|
| `loads` | (20,) | The first 20 buckling loads, in N |
| `max_disps` | (21,) | The largest rotation in the base state and in each of the 20 modes. The name is historical: these are not displacements |
| `U`, `UR` | (3, frames) | Displacement (mm) and rotation (rad) of the top reference point. Row 2 is the axial direction. Compression is negative |
| `RF`, `RM` | (3, frames) | Reaction force (N) and moment (N mm) at the same point |

`result_status` has four values:

| Value | Meaning | `3d` | `7d` |
|---|---|---:|---:|
| `complete` | Coilable, with a compression analysis | $d3_complete | $d7_complete |
| `not_coilable` | Not coilable, so no compression analysis ran | $d3_not_coilable | $d7_not_coilable |
| `buckling_failed` | The buckling analysis gave no result | $d3_buckling_failed | $d7_buckling_failed |
| `riks_failed` | Coilable, but the compression analysis gave no result | $d3_riks_failed | $d7_riks_failed |

Every design has a row. A design that is not coilable has empty cells in the
columns of the compression analysis. In version 1.0, no design has the status
`buckling_failed` or `riks_failed`, because the failed designs ran again.

`coilable` comes from the first buckling mode. A design is coilable if the
top turns around the axis and does not move sideways.

| Class | Meaning | `3d` | `7d` |
|---|---|---:|---:|
| 0 | Not coilable | $d3_class0 | $d7_class0 |
| 1 | Coilable. In `3d`: material strain of at most 0.02 | $d3_class1 | $d7_class1 |
| 2 | Only `3d`: coilable, with a material strain above 0.02 | $d3_class2 | - |

## Read this before you use the data

**The two datasets do not have the same classes.** The 7D beam section has
stiffness values but no shape, so Abaqus gives no material strain. Class 1 of
`7d` therefore includes designs whose material yields. `7d` has no class 2.

**Some class 1 labels of `3d` are uncertain.** The compression analysis can
stop before the design is fully compressed. The measured strain is then only
a lower bound, and the design can belong in class 2. This applies to the
$d3_uncertain class 1 designs of `3d` with a `max_compression` below 0.8.
A class 2 label is always certain. The labels of `7d` do not depend on the
compression analysis.

**Many curves are not complete.** The compression analysis stopped before 80%
compression in $d3_early of the $d3_coilable coilable designs of `3d`, and in
$d7_early of the $d7_coilable coilable designs of `7d`.

**An empty `energy` is not a failure.** The energy exists only if the stress
has a peak and the curve continues for a strain of at least 0.05 after it.
The exact rules are in `post_processing.py`. `energy` has a value for
$d3_energy designs of `3d` and $d7_energy designs of `7d`. If the curve stops
before strain 1, the calculation adds a last point with zero stress at
strain 1.

**Some 7D curves turn around.** In about 200 designs of `7d`, the solver
reverses and stretches the structure, in the worst case to hundreds of times
its height. `U[2]` is then positive. This is not physical. `max_compression`
ignores the stretching, and none of these designs has an `energy`. Remove the
frames with a positive `U[2]` before you use such a curve.

**The force can jump in the last frames.** In $d3_jumps designs of `3d` and
$d7_jumps designs of `7d`, the largest axial force of the last 10 frames is
more than 10 times the largest force before. A part of this can be contact
at full compression, and a part is numerical. Look at the last frames before
you use the largest force of a curve.

**The f3dasm job status does not show failures.** `jobs.csv` says FINISHED
for every design. Use `result_status`.

## How the data was made

All simulations ran with Abaqus 2024. The code is in `code.zip`, a snapshot
of abaqus2py 1.3.0 (https://doi.org/10.5281/zenodo.25598127, source at
https://github.com/bessagroup/abaqus2py/releases/tag/v1.3.0). Install the
package itself with `pip install abaqus2py==1.3.0 f3dasm==2.4.1`. You need an
Abaqus licence to run the scripts. You do not need Abaqus to use the data.

`3d` is one run of December 2026. Each coilable design first ran with the
solver configuration `standard`. If its class was not certain, up to four
other configurations ran, in a fixed order. `riks_configuration` names the
configuration of the result that was kept. The physical model is the same in
all of them. The file `riks_solver/sequence.yaml` lists the settings.

`7d` joins runs of July 2026 and December 2026:

- 13,994 designs come from the July run. Its code was older than the
  snapshot, and its buckling solver had a limit of 300 iterations.
- The July run gave no result for the other 36,006 designs. Most of them
  failed because the old code refused a G / E of 1/3 or less. They ran again
  in December with corrected code and a limit of 10,000 iterations. For 130
  of them, the buckling analysis did not start or did not finish in that run,
  so they ran once more with the same code.
- The settings of the compression analysis are the same in all these runs.

The data does not say which run a design comes from.
