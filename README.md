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

## Problem 1: Bees Algorithm (TSP and continuous functions)

The basic Bees Algorithm of Pham et al. (2006), as presented in Lecture 6 ("Clever Algorithms"): ns scouts, nb best sites, ne elite sites, nre/nrb recruited bees, the fittest bee retained per site, and ns − nb fresh random scouts each cycle. One shared implementation (`bees.py`) is used for both parts; only the solution representation, the neighbourhood move and the objective change.

### Files

| File | Purpose |
|---|---|
| `tsp.py` | TSPLIB loading and validation, rounded EUC_2D distances, tour length, tour validation, swap and reversal moves |
| `functions.py` | Sphere, Rosenbrock, Rastrigin and Ackley (SFU definitions) with bounds |
| `bees.py` | The Bees Algorithm with an evaluation counter and best-so-far log |
| `validate.py` | Header checks, distance check against the published optimal tours, move tests, function checks |
| `run_tsp.py` | Part A experiments (raw results and convergence logs) |
| `analyse_tsp.py` | Part A summary table, convergence plots and route plot |
| `run_continuous.py` | Part B experiments (raw results and convergence logs) |
| `analyse_continuous.py` | Part B summary table, Rastrigin convergence plot and D = 30 boxplots |

### Commands (run from the repository root)

```bash
python problem1/validate.py
python problem1/run_tsp.py --instance berlin52      # one instance (both neighbourhoods, 10 seeds)
python problem1/run_tsp.py                          # all 120 TSP runs (about 1-2 minutes)
python problem1/analyse_tsp.py
python problem1/run_continuous.py                   # all 80 continuous runs (under a minute)
python problem1/analyse_continuous.py
```

### Part A settings (the same for both neighbourhoods)

| Setting | Value |
|---|---|
| Budget | 30,000 evaluations per run (initial scouts, recruited bees and fresh scouts all counted, rejected ones included); the final cycle may be incomplete |
| Seeds | 0–9, the same for swap and reversal |
| ns (scout bees) | 20 |
| nb (best sites) | 4 |
| ne (elite sites) | 1 |
| nre (bees per elite site) | 50 |
| nrb (bees per other best site) | 20 |
| Evaluations per cycle | ne·nre + (nb − ne)·nrb + (ns − nb) = 50 + 60 + 16 = 126 (about 238 cycles) |
| Site abandonment / shrinking | Not used (basic BA of Pham et al. 2006); a TSP neighbour is one move, so there is no patch size to shrink |
| Initial scouts / fresh scouts | Uniformly shuffled permutations with city 1 fixed first |
| Neighbourhood | One random move per recruited bee: swap two positions, or reverse the segment between two positions (positions 2..n, so city 1 stays first) |
| Retained solution | The fittest bee of each site (the scout is replaced only if a recruit is strictly shorter) |
| Distances | TSPLIB EUC_2D: d = floor(√((a_i−a_j)² + (b_i−b_j)²) + 0.5), each leg rounded, return leg included |

The settings were chosen by comparing six candidates (including the lecture's example ns = 100, nb = 10, ne = 2, nre = 40, nrb = 20) on berlin52 and ch150 with separate tuning seeds 100–102, never the experiment seeds. Fewer scouts and more bees on the elite site performed best within the 30,000-evaluation budget.

`problem1/data/opt_tours/` holds TSPLIB's published optimal tours (copied from the GitHub mirror https://github.com/pdrozdowski/TSPLib.Net). They are used **only** in `validate.py` to check that the distance code reproduces the published optimal lengths, never to initialise or guide the BA.

### Part A outputs

| File | Contents |
|---|---|
| `results/tsp/runs.csv` | Per run: seed, initial best, final length, gap %, runtime, evaluations, final tour (city ids from 1) |
| `results/tsp/convergence/<instance>.csv` | Best-so-far length every 100 evaluations, per neighbourhood and seed |
| `results/tsp/summary.csv`, `summary.md` | Summary table |
| `figures/tsp_convergence_berlin52.*`, `tsp_convergence_ch150.*` | Convergence plots with the optimum marked |
| `figures/tsp_route_berlin52.*` | Shortest berlin52 tour found over all runs |

Gap (%) = 100 · (L_BA − L*) / L*, with L* the optimal length from the brief.

### Part B settings

| Setting | Value |
|---|---|
| Functions and bounds | Sphere [−5.12, 5.12], Rosenbrock [−5, 10], Rastrigin [−5.12, 5.12], Ackley [−32.768, 32.768] (a = 20, b = 0.2, c = 2π) |
| Dimensions | D = 10 and D = 30 |
| Budget and seeds | 30,000 evaluations per run, seeds 0–9 |
| BA settings | The same as Part A: ns = 20, nb = 4, ne = 1, nre = 50, nrb = 20 (126 evaluations per cycle). Compared with four alternatives, including the lecture's example (100, 10, 2, 40, 20), on tuning seeds 100–102; best mean rank over the 8 cases |
| Scouts | Uniform random vector within the bounds |
| Neighbourhood | Per coordinate, an independent uniform change in [−10 %, +10 %] of (upper − lower), then clipped to the bounds; no shrinking (fixed by the brief) |

### Part B outputs

| File | Contents |
|---|---|
| `results/continuous/runs.csv` | Per run: seed, initial best, final value, runtime, evaluations, final vector |
| `results/continuous/convergence/<function>_D<dim>.csv` | Best-so-far value every 100 evaluations, per seed |
| `results/continuous/summary.csv`, `summary.md` | Summary table (function, D, best, mean, std, mean runtime) |
| `figures/cont_convergence_rastrigin_D10.*` | Rastrigin D = 10 convergence (log-scale y axis) |
| `figures/cont_boxplots_D30.*` | Four boxplot panels of final values at D = 30 |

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
