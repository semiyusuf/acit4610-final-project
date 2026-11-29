# ACIT4610 Final Group Project 2026 – Group 4

**Member:** Yusuf Salad Yusuf

| Folder | Contents |
|---|---|
| `problem1/` | Bees Algorithm: TSP (Part A) and continuous functions (Part B) |
| `problem2/` | Evolution Strategies for portfolio optimisation |
| `scripts/` | Data download script |

## Setup

Tested with Python 3.11 on Windows.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\Activate.ps1
# macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependencies (pinned in `requirements.txt`): numpy 2.4.6, pandas 3.1.1, matplotlib 3.11.2.

## Data

The original datasets are included in the repository. To download them again:

```bash
python scripts/download_data.py
```

| Problem | Files | Source |
|---|---|---|
| 1 | eil51, berlin52, st70, eil76, kroA100, ch150 (`.tsp`) | TSPLIB, Heidelberg University: https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/ |
| 2 | port1–port5 (`.txt`) | OR-Library, Brunel University: https://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html |

Note: the TSPLIB server's TLS certificate had expired when checked (9 November 2026), so the download script skips certificate verification for that host only. The files are still checked after download.

---

## Problem 2: Portfolio optimisation with Evolution Strategies

Minimise portfolio variance V(w) = wᵀΣw subject to wᵢ ≥ 0, Σwᵢ = 1 and R(w) = rᵀw ≥ R_min, using three ES variants on the 15 test cases (5 OR-Library datasets × 3 return targets).

### Files

| File | Purpose |
|---|---|
| `data_loader.py` | Parses an OR-Library file and builds r, s, C and Σᵢⱼ = sᵢ·sⱼ·Cᵢⱼ |
| `targets.py` | R_eq, r_max and R_min(α) = (1 − α)·R_eq + α·r_max; builds the 15 cases |
| `repair.py` | Simplex projection, return-target repair and the feasibility check |
| `es.py` | Evaluation counter + archive, (1+1)-ES, (μ+λ)-ES and (μ,λ)-ES |
| `validate.py` | Parser checkpoint (port1), brief example, repair tests, target table |
| `run_experiments.py` | Runs the experiments and saves raw per-run results and convergence logs |
| `analyse.py` | Builds the summary tables and the convergence plot |

### Commands (run from the repository root)

```bash
# 1. Check the data loading, targets and repair
python problem2/validate.py

# 2a. One test case (all three variants, 10 seeds)
python problem2/run_experiments.py --case port1_alpha050

# 2b. The full experiment set (15 cases x 3 variants x 10 seeds = 450 runs, about 10-15 minutes)
python problem2/run_experiments.py

# 3. Tables and convergence plot
python problem2/analyse.py
```

`run_experiments.py --case` overwrites `results/runs.csv` and `results/best_weights.jsonl` with that case only, so run the full set before `analyse.py`.

### Settings

| Setting | Value |
|---|---|
| Return targets | α ∈ {0.25, 0.50, 0.75} |
| Budget | 30,000 objective evaluations per run (initialisation and rejected candidates counted) |
| Seeds | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (the same for every case and variant; `numpy.random.default_rng(seed)`) |
| Initialisation | Weights uniform in [0, 1], then repaired |
| Initial step size | 0.1/√n (scalar for (1+1)-ES, per coordinate for population ES) |
| Step-size bounds | [10⁻⁸, 1.0] after every update |
| (1+1)-ES | σ ← σ·exp(1/3) if the child is strictly better, else σ ← σ·exp(−1/12) |
| Population ES | μ = 10, λ = 70 (last batch smaller so the budget is not exceeded) |
| Recombination | Two different parents chosen uniformly; weights averaged, step sizes geometric mean |
| Self-adaptation | σ′ᵢ = σᵢ·exp(τ′·Z₀ + τ·Zᵢ), τ′ = 1/√(2n), τ = 1/√(2√n) |
| Survivor selection | (μ+λ): best μ of parents + offspring; (μ,λ): best μ of offspring only |
| Archive | Best feasible allocation seen (including initialisation); returned at the end; not used for parent selection |
| Repair | Simplex projection (sort-based, Duchi et al. 2008), then return repair towards the asset with r_max |
| Feasibility tolerance | wᵢ ≥ −10⁻⁸, \|Σwᵢ − 1\| ≤ 10⁻⁸, R(w) ≥ R_min − 10⁻⁸ |
| Convergence log | Archive-best variance every 100 evaluations |

### Outputs

| File | Contents |
|---|---|
| `results/targets.csv` | R_eq, r_max, R_min and the equal-weight variance for each case |
| `results/runs.csv` | Raw per-run results: variance, expected return, runtime, feasibility, diagnostics |
| `results/best_weights.jsonl` | Best feasible allocation of every run |
| `results/convergence/<case>.csv` | Archive-best variance every 100 evaluations, per variant and seed |
| `results/summary.csv`, `summary.md` | Required summary table (15 cases × 3 variants) |
| `results/comparison.csv` | Mean variance per case, one column per variant |
| `results/diagnostics.csv` | Final step sizes, (1+1) success rate, generations where the (μ,λ) population best got worse |
| `figures/convergence_port5_alpha050.png` / `.pdf` | Convergence plot (mean of 10 runs, all three variants) |

Runtimes are wall-clock times measured with `time.perf_counter()` and will differ between machines.
