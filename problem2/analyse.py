"""Build the Problem 2 summary tables and the convergence plot from the raw results.

Run after run_experiments.py:   python problem2/analyse.py

Outputs:
    results/summary.csv             15 cases x 3 variants: the required statistics
    results/summary.md              the same table, formatted for the report
    results/comparison.csv          mean variance per case, one column per variant
    results/diagnostics.csv         step sizes, success rate, comma-selection set-backs
    figures/convergence_port5_alpha050.png  (and .pdf)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
VARIANT_ORDER = ["(1+1)-ES", "(mu+lambda)-ES", "(mu,lambda)-ES"]
LABELS = {"(1+1)-ES": "(1+1)-ES", "(mu+lambda)-ES": "(μ+λ)-ES", "(mu,lambda)-ES": "(μ,λ)-ES"}
COLOURS = {"(1+1)-ES": "#D97757", "(mu+lambda)-ES": "#3B6FB6", "(mu,lambda)-ES": "#4A8C5C"}


def summary_table(runs):
    """Required statistics: variance stats over valid runs, runtime over all 10 runs."""
    rows = []
    for (case, variant), g in runs.groupby(["case", "variant"], sort=False):
        valid = g[g["feasible"]]
        rows.append({
            "case": case,
            "variant": variant,
            "n_assets": int(g["n_assets"].iloc[0]),
            "target_return": g["R_min"].iloc[0],
            "best_variance": valid["variance"].min(),
            "mean_variance": valid["variance"].mean(),
            "std_variance": valid["variance"].std(ddof=1),
            "feasible_runs": f"{len(valid)}/{len(g)}",
            "mean_runtime_s": g["runtime_s"].mean(),
        })
    df = pd.DataFrame(rows)
    df["variant"] = pd.Categorical(df["variant"], VARIANT_ORDER, ordered=True)
    return df.sort_values(["case", "variant"]).reset_index(drop=True)


def write_markdown(summary, path):
    lines = ["| Case | n | Target return | Variant | Best variance | Mean variance | Std | Feasible | Mean runtime (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.case} | {r.n_assets} | {r.target_return:.6f} | {LABELS[r.variant]} | "
                     f"{r.best_variance:.4e} | {r.mean_variance:.4e} | {r.std_variance:.2e} | "
                     f"{r.feasible_runs} | {r.mean_runtime_s:.2f} |")
    #path.write_text("\n".join(lines) + "\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convergence_plot(case="port5_alpha050"):
    curves = pd.read_csv(RESULTS / "convergence" / f"{case}.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for variant in VARIANT_ORDER:
        mean = curves[curves["variant"] == variant].groupby("evaluations")["best_variance"].mean()
        ax.plot(mean.index, mean.values, label=LABELS[variant], color=COLOURS[variant], linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Mean archive-best portfolio variance (log scale)")
    ax.set_title(f"Convergence on {case} (mean of 10 runs)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"convergence_{case}.{ext}", dpi=200)
    plt.close(fig)


def main():
    runs = pd.read_csv(RESULTS / "runs.csv")
    assert (runs["evaluations"] == 30_000).all(), "every run must use exactly 30,000 evaluations"

    summary = summary_table(runs)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    write_markdown(summary, RESULTS / "summary.md")

    comparison = summary.pivot(index="case", columns="variant", values="mean_variance")[VARIANT_ORDER]
    comparison["best_variant"] = comparison.idxmin(axis=1)
    comparison.to_csv(RESULTS / "comparison.csv")

    diagnostics = runs.groupby("variant").agg(
        mean_final_sigma=("final_sigma", "mean"),
        mean_success_rate=("success_rate", "mean"),
        mean_generations=("generations", "mean"),
        mean_pop_best_worsened=("pop_best_worsened", "mean"),
        feasible_runs=("feasible", "sum"),
        mean_runtime_s=("runtime_s", "mean"),
    ).reindex(VARIANT_ORDER)
    diagnostics.to_csv(RESULTS / "diagnostics.csv")

    convergence_plot()

    pd.set_option("display.width", 200)
    print(comparison.to_string(float_format=lambda x: f"{x:.4e}"))
    print()
    print(diagnostics.to_string(float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
