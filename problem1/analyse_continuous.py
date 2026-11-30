"""Problem 1, Part B: summary table, Rastrigin convergence plot and D=30 boxplots.

Run after run_continuous.py:   python problem1/analyse_continuous.py

Outputs:
    results/continuous/summary.csv, summary.md
    figures/cont_convergence_rastrigin_D10.png/.pdf   mean best-so-far over 10 runs (log-scale y axis)
    figures/cont_boxplots_D30.png/.pdf                four panels, final values at D = 30
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "continuous"
FIGURES = HERE / "figures"
ORDER = ["sphere", "rosenbrock", "rastrigin", "ackley"]
NAMES = {"sphere": "Sphere", "rosenbrock": "Rosenbrock", "rastrigin": "Rastrigin", "ackley": "Ackley"}


def summary_table(runs):
    g = runs.groupby(["function", "dim"])["final_value"]
    df = pd.DataFrame({
        "best": g.min(), "mean": g.mean(), "std": g.std(ddof=1),
        "mean_initial_best": runs.groupby(["function", "dim"])["initial_best"].mean(),
        "mean_runtime_s": runs.groupby(["function", "dim"])["runtime_s"].mean(),
        "runs": g.count(),
    }).reset_index()
    df["function"] = pd.Categorical(df["function"], ORDER, ordered=True)
    return df.sort_values(["function", "dim"]).reset_index(drop=True)


def write_markdown(df, path):
    lines = ["| Function | D | Best | Mean | Std | Mean initial best | Mean runtime (s) |", "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {NAMES[r.function]} | {r.dim} | {r.best:.4g} | {r['mean']:.4g} | {r['std']:.3g} | "
                     f"{r.mean_initial_best:.4g} | {r.mean_runtime_s:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rastrigin_plot():
    curves = pd.read_csv(RESULTS / "convergence" / "rastrigin_D10.csv")
    mean = curves.groupby("evaluations")["best_value"].mean()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(mean.index, mean.values, color="#3B6FB6", linewidth=2, label="Mean of 10 runs")
    ax.set_yscale("log")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Mean best-so-far f(x) (log scale)")
    ax.set_title("BA convergence on Rastrigin, D = 10 (global minimum f = 0)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"cont_convergence_rastrigin_D10.{ext}", dpi=200)
    plt.close(fig)


def boxplots(runs):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    for ax, name in zip(axes, ORDER):
        vals = runs[(runs["function"] == name) & (runs["dim"] == 30)]["final_value"]
        ax.boxplot(vals, widths=0.5)
        ax.set_title(f"{NAMES[name]} (D = 30)")
        ax.set_xticks([])
        ax.set_ylabel("Final best f(x)")
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Final values over 10 runs at D = 30 (each panel has its own y-axis scale)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"cont_boxplots_D30.{ext}", dpi=200)
    plt.close(fig)


def main():
    runs = pd.read_csv(RESULTS / "runs.csv")
    assert (runs["evaluations"] == 30_000).all(), "every run must use exactly 30,000 evaluations"
    FIGURES.mkdir(exist_ok=True)
    summary = summary_table(runs)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    write_markdown(summary, RESULTS / "summary.md")
    rastrigin_plot()
    boxplots(runs)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
