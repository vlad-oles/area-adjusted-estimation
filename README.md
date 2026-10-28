# Area-adjusted estimation for binary maps

Code and simulation summaries for reproducing the paper below, plus a command-line tool for adaptive stratified sampling of binary maps:

> Oles V, Boschetti L, Roy DP, Dykhovychnyi O, Tubiello F, Mollicone D "*Accounting for needles amongst the earth observation haystacks: accurate area estimation of rare classes*"

The algorithm accounts for map misclassification by iteratively prompting the user to
sample units from two strata defined by the mapped classes, collecting the resulting
misclassification counts, and updating the estimated Class 1 area until the target
precision is achieved.

## How it works

Given a map that classifies every unit (e.g. pixel) into either Class 1 (the target class, such as deforested land) or Class 2 (the background, such as stable forest), the estimated true area of Class 1 is:

$$\hat{N}_{\bullet 1} = \left(1 - \frac{x_1}{n_1}\right) N_{1\bullet} + \frac{x_2}{n_2} N_{2\bullet}$$

where $x_1, x_2$ are misclassification counts from samples of size $n_1, n_2$ drawn from each stratum (i.e. mapped Class 1 and mapped Class 2, respectively).

At each iteration the tool:
1. Tells you how many units to sample from each class
2. Asks you to label them and report misclassification counts
3. Updates the area estimate and its credible interval
4. Adaptively reallocates the next batch to minimise posterior variance
5. Stops once the credible interval falls within the target precision bounds

## Requirements

The command-line tool requires NumPy and SciPy. The paper notebooks were tested with Python 3.12. Install their dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Generating new simulations additionally requires MPI and `mpi4py`.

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

### Work mode

```bash
python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05 --batch 100
```

You will be prompted each iteration to label a batch of units and enter the misclassification counts.

Press `Ctrl+C` at any time to stop early. If the program is interrupted, the current progress is automatically saved to a checkpoint file so the run can be resumed later.

### Simulation mode

For testing, a random oracle can play the role of the human labeller:

```bash
python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05 --batch 100 --simulate --true-p1 0.1 --true-p2 0.05
```

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--N1` | *(required)* | mapped unit count for Class 1 (target), N₁. |
| `--N2` | *(required)* | mapped unit count for Class 2 (background), N₂. |
| `--delta` | `0.1` | relative error target, δ |
| `--alpha` | `0.05` | significance level, α |
| `--batch` | `100` | number of units to label per iteration, b |
| `--simulate` | — | enable simulation mode |
| `--true-p1` | `0.1` | true misclassification rate in mapped Class 1 (simulation only) |
| `--true-p2` | `0.05` | true misclassification rate in mapped Class 2 (simulation only) |
| `--seed` | `666` | random seed (simulation only) |

Checkpoint files are automatically named using the run parameters, so restarting the program with the same arguments allows interrupted runs to be resumed.

## Example output

```
╔════════════════════════════════════════════════════════════╗
║  Class 1 Area Estimation via Adaptive Stratified Sampling  ║
╚════════════════════════════════════════════════════════════╝
  N₁. = 5,000   N₂. = 95,000   N = 100,000
  δ = 0.1   α = 0.05   batch size b = 100

...

  ┌─ Iteration 23 Results ───────────────────────────────────
  │  Total sample size     : n₁ = 263  n₂ = 2,037
  │  Misclassifications    : x₁ = 20  x₂ = 87
  │  Estimate N̂.₁          : 8,677.2
  │  95% credible interval : [7,889.4,  9,594.8]
  │  Precision target      : [7,888.4,  9,641.3]
  │  Target achieved?      : ✓ YES — stopping.
  └──────────────────────────────────────────────────

══════════════════════════════════════════════════════════
  FINAL ESTIMATE        : N̂.₁ = 8,677.2
  95% credible interval : [7,889.4,  9,594.8]
  Total sample size     : n₁ = 263  n₂ = 2,037  n = 2,300
══════════════════════════════════════════════════════════
```

## What to enter when prompted

At each iteration you are asked to sample the specified number of units from each stratum and manually verify their true class labels:

- **Δx₁** — how many of the mapped Class 1 units are actually Class 2 (false positives)
- **Δx₂** — how many of the mapped Class 2 units are actually Class 1 (false negatives)

In a remote sensing workflow these would typically be verified against high-resolution imagery or field data.

## Precision criterion

Sampling continues until the (1−α) credible interval $[\hat{N}^L_{\bullet 1}, \hat{N}^U_{\bullet 1}]$ satisfies:

$$[\hat{N}_{\bullet 1}^L,\ \hat{N}_{\bullet 1}^U]\ \subseteq\ \left[\frac{\hat{N}_{\bullet 1}}{1+\delta},\ \frac{\hat{N}_{\bullet 1}}{1-\delta}\right]$$

i.e. the interval is entirely within δ relative precision of the point estimate.

## Checkpointing and resuming runs

The program automatically saves progress after each completed iteration to a checkpoint file.

The checkpoint filename encodes the run parameters. For example:

```
N1=5000_N2=95000_delta=0.1_alpha=0.05_b=100.checkpoint.json
```

This allows long labeling sessions to be interrupted and resumed later.

If you restart the program with the **same parameters**, it will detect the checkpoint file and ask whether to resume:

```
Found interrupted run checkpoint:
  N1=5000_N2=95000_delta=0.1_alpha=0.05_b=100.checkpoint.json  
Resume from saved state? [y/n]
```

- `y` resumes the run from the last completed iteration.
- `n` deletes the checkpoint and starts a new run.

When the algorithm reaches the final estimate and exits normally, the checkpoint file is automatically deleted.


