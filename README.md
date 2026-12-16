# Area-adjusted estimation for binary maps

Code and simulation summaries for reproducing the paper below, plus a command-line tool for adaptive stratified sampling of binary maps:

> Oles V, Boschetti L, Roy DP, Dykhovychnyi O, Tubiello F, Mollicone D "*Accounting for needles amongst the earth observation haystacks: accurate area estimation of rare classes*"

The algorithm uses reference labels from the two mapped classes to account for map misclassification when estimating the area of Class 1.

## How it works

Given a map that classifies every unit (e.g. pixel) into either Class 1 (the target class, such as deforested land) or Class 2 (the background, such as stable forest), the estimated true area of Class 1 is:

$$\hat{N}_{\bullet 1} = \left(1 - \frac{x_1}{n_1}\right) N_{1\bullet} + \frac{x_2}{n_2} N_{2\bullet}$$

where $x_1, x_2$ are misclassification counts from samples of size $n_1, n_2$ drawn from each stratum (i.e. mapped Class 1 and mapped Class 2, respectively).

1. Sample one unit from mapped Class 1 and one from mapped Class 2. Enter the reference class of each unit when prompted.
2. After both labels are entered, the tool calculates the area estimate and its credible interval. It stops if the entire interval lies within the target precision bounds.
3. Otherwise, the tool selects the stratum for the next unit. It selects mapped Class 1 when the current sample-size ratio $n_1/n_2$ is below the target ratio calculated from the mapped areas and posterior mean misclassification rates. It selects mapped Class 2 otherwise, including ties.
4. After each additional reference label, the tool updates the estimate and credible interval and checks the stopping criterion again.

## Requirements and installation

The command-line tool needs only Python, NumPy and SciPy. No special hardware is required.

We tested the tool and notebooks on Windows 11 with Python 3.12.7. Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

A clean install took **about 2 minutes**, including downloads.

Only `simulations/simulate.py` requires MPI and `mpi4py`. We verified the import with Microsoft MPI 10.1 and `mpi4py` 4.1.2.

## Reproducing the paper

Start `jupyter lab` from the repository root, open a notebook in `visualizations/`, and run all cells. The notebooks also run directly from `visualizations/`.

| Paper item | Notebook |
|---|---|
| Figure 1 | `figure_1.ipynb` |
| Figure 2; Figures S1–S2 | `figure_2_S1_S2.ipynb` |
| Figure 3 | `figure_3.ipynb` |
| Figure 4 | `figure_4.ipynb` |
| Figure 5 | `figure_5.ipynb` |
| Tables S2–S4 | `tables_S2_S4.ipynb` |

All paper figures are saved as `outputs/figures/figure_1.png` through `figure_5.png`, plus `figure_S1.png` and `figure_S2.png`. Numeric CSV tables are saved in `outputs/tables/`. All figures use the shared plotting style and 300 dpi export setting.

Grid analyses use the 35 published summaries in `data/published_summaries/`, with 10,000 runs per configuration; raw simulation archives are not required. `data/manifest.json` maps notebooks to outputs and records input SHA-256 checksums. All manifest paths are relative to the repository root.

The historical simulation-generating revision and seed scheme have not yet been verified.

## Usage examples

### Using your own map

Set `--N1` and `--N2` to your map's Class 1 and Class 2 unit counts, respectively.

```bash
python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05
```

Press `Ctrl+C` to pause. To resume, run the same command and accept the checkpoint prompt.

### Demo with simulated data

The demo generates its own labels and took **22–26 seconds** on the test desktop.

```bash
python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05 --simulate --true-p1 0.1 --true-p2 0.05
```

**Expected output with the default seed of 666**

```text
After 2,428 observations (n₁ = 161, n₂ = 2,267):
  Misclassifications: x₁ = 15, x₂ = 115
  Class 1 area estimate: 9,353.3
  95% credible interval: [8,503.1, 10,279.6]
  Precision target: [8,503.0, 10,392.6]
Precision target reached.
```

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--N1` | *(required)* | mapped unit count for Class 1 (target), N₁. |
| `--N2` | *(required)* | mapped unit count for Class 2 (background), N₂. |
| `--delta` | `0.1` | relative error target, δ |
| `--alpha` | `0.05` | significance level, α |
| `--simulate` | — | enable simulation mode |
| `--true-p1` | `0.1` | true misclassification rate in mapped Class 1 (simulation only) |
| `--true-p2` | `0.05` | true misclassification rate in mapped Class 2 (simulation only) |
| `--seed` | `666` | random seed (simulation only) |

## What to enter when prompted

Draw a unit from the requested mapped class and determine its reference class, for example from high-resolution imagery or field data. Enter `1` if the reference label is the target class or `2` if it is the background class. The tool counts a misclassification whenever the reference class differs from the mapped class.

Here is how the interactive example starts when both initial reference labels agree with the map.

```text
Sample one unit from mapped Class 1. Enter its reference class [1/2]: 1
Sample one unit from mapped Class 2. Enter its reference class [1/2]: 2
```

## Precision criterion

Sampling continues until the (1−α) credible interval $[\hat{N}^L_{\bullet 1}, \hat{N}^U_{\bullet 1}]$ satisfies:

$$[\hat{N}_{\bullet 1}^L,\ \hat{N}_{\bullet 1}^U]\ \subseteq\ \left[\frac{\hat{N}_{\bullet 1}}{1+\delta},\ \frac{\hat{N}_{\bullet 1}}{1-\delta}\right]$$

i.e. the interval is entirely within δ relative precision of the point estimate.

## Checkpointing and resuming runs

The tool saves progress after each reference label, including the first one. Restart it with the same parameters to resume at the next observation. The checkpoint filename encodes the run parameters.

```
Found interrupted run checkpoint:
  N1=5000_N2=95000_delta=0.1_alpha=0.05.checkpoint.json
Resume from saved state? [y/n]:
```

- `y` continues from the last saved observation.
- `n` deletes the checkpoint and starts a new run.

When the algorithm reaches the final estimate and exits normally, the checkpoint file is automatically deleted.

## Code and license

The [source code](https://github.com/vlad-oles/area-adjusted-estimation) is available under the [MIT License](LICENSE).
