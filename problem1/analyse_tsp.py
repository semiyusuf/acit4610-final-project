"""Problem 1, Part A: summary table, convergence plots and route plot.

Run after run_tsp.py:   python problem1/analyse_tsp.py

Outputs:
    results/tsp/summary.csv, summary.md       instance, cities, optimum, best/mean/std length, mean gap, mean runtime
    figures/tsp_convergence_berlin52.png/.pdf  mean best-so-far over 10 runs, both neighbourhoods, optimum marked
    figures/tsp_convergence_ch150.png/.pdf
    figures/tsp_route_berlin52.png/.pdf        shortest valid berlin52 tour over all runs
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsp import INSTANCES, gap_percent, is_valid_tour, load_tsp

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "tsp"
FIGURES = HERE / "figures"
ORDER = list(INSTANCES)
MOVES = ["swap", "reversal"]
COLOURS = {"swap": "#D97757", "reversal": "#3B6FB6"}
LABELS = {"swap": "Swap (exchange two cities)", "reversal": "Segment reversal"}


def summary_table(runs):
    rows = []
    for (inst, move), g in runs.groupby(["instance", "neighbourhood"]):
        rows.append({
            "instance": inst, "neighbourhood": move, "cities": int(g["cities"].iloc[0]),
            "optimum": int(g["optimum"].iloc[0]),
            "best_length": int(g["final_length"].min()),
            "mean_length": g["final_length"].mean(),
            "std_length": g["final_length"].std(ddof=1),
            "mean_gap_percent": g["gap_percent"].mean(),
            "mean_initial_best": g["initial_best"].mean(),
            "mean_runtime_s": g["runtime_s"].mean(),
            "runs": len(g),
        })
    df = pd.DataFrame(rows)
    df["instance"] = pd.Categorical(df["instance"], ORDER, ordered=True)
    df["neighbourhood"] = pd.Categorical(df["neighbourhood"], MOVES, ordered=True)
    return df.sort_values(["instance", "neighbourhood"]).reset_index(drop=True)


def write_markdown(df, path):
    lines = ["| Instance | Cities | Optimum | Neighbourhood | Best | Mean | Std | Mean gap (%) | Mean runtime (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.instance} | {r.cities} | {r.optimum} | {r.neighbourhood} | {r.best_length} | "
                     f"{r.mean_length:.1f} | {r.std_length:.1f} | {r.mean_gap_percent:.2f} | {r.mean_runtime_s:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convergence_plot(name):
    curves = pd.read_csv(RESULTS / "convergence" / f"{name}.csv")
    optimum = INSTANCES[name][1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for move in MOVES:
        mean = curves[curves["neighbourhood"] == move].groupby("evaluations")["best_length"].mean()
        ax.plot(mean.index, mean.values, label=LABELS[move], color=COLOURS[move], linewidth=2)
    ax.axhline(optimum, color="#4A8C5C", linestyle="--", linewidth=1.5, label=f"Optimal length ({optimum})")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Mean best-so-far tour length")
    ax.set_title(f"BA convergence on {name} (mean of 10 runs)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"tsp_convergence_{name}.{ext}", dpi=200)
    plt.close(fig)


def route_plot(runs, name="berlin52"):
    g = runs[runs["instance"] == name]
    best = g.sort_values(["final_length", "neighbourhood", "seed"]).iloc[0]
    inst = load_tsp(name)
    tour = np.array([int(c) - 1 for c in best["tour"].split()])
    assert is_valid_tour(tour, inst.n) and inst.length(tour) == best["final_length"]
    closed = np.append(tour, tour[0])                       # draw the return leg to city 1
    xy = inst.coords[closed]

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#3B6FB6", linewidth=1.4, zorder=1)
    ax.scatter(inst.coords[:, 0], inst.coords[:, 1], s=22, color="#1F1F1F", zorder=2)
    ax.plot(xy[-2:, 0], xy[-2:, 1], "-", color="#D97757", linewidth=2.2, zorder=1, label="Return leg to city 1")
    ax.scatter(*inst.coords[0], s=120, marker="*", color="#D97757", zorder=3, label="Start: city 1")
    gap = gap_percent(best["final_length"], inst.optimum)
    ax.set_title(f"Shortest berlin52 tour found: {best['neighbourhood']} neighbourhood, seed {best['seed']}\n"
                 f"length {best['final_length']} (optimum {inst.optimum}), gap {gap:.2f} %, start city 1")
    ax.set_xlabel("x coordinate")
    ax.set_ylabel("y coordinate")
    ax.legend(loc="upper left")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"tsp_route_{name}.{ext}", dpi=200)
    plt.close(fig)
    return best


def main():
    runs = pd.read_csv(RESULTS / "runs.csv")
    assert (runs["evaluations"] == 30_000).all(), "every run must use exactly 30,000 evaluations"
    FIGURES.mkdir(exist_ok=True)

    summary = summary_table(runs)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    write_markdown(summary, RESULTS / "summary.md")
    for name in ("berlin52", "ch150"):
        convergence_plot(name)
    best = route_plot(runs)

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nRoute plot: berlin52, {best['neighbourhood']}, seed {best['seed']}, length {best['final_length']}")


if __name__ == "__main__":
    main()
