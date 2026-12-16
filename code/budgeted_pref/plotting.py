"""Figures backed exclusively by validated measurements or calibration data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_utils import read_json, write_csv, write_json


METHOD_COLORS = {
    "uniform_hard": "#4C78A8", "uniform_soft": "#F58518", "uncertainty": "#54A24B",
    "fixed_cascade": "#B279A2", "update_risk": "#E45756", "sensitivity_only": "#72B7B2",
    "sharp_adapted": "#FF9DA6", "w_sharp_adapted": "#9D755D",
}


def _style_axis(ax) -> None:
    ax.grid(False)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")


def _save_figure(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=300, bbox_inches="tight", facecolor="white")


def plot_cost_quality(summary_path: str | Path, output_dir: str | Path, cost_field: str = "total_cost") -> list[str]:
    if cost_field not in {"total_cost", "judging_cost"}:
        raise ValueError("cost_field must be total_cost or judging_cost")
    import csv
    with Path(summary_path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output_dir = Path(output_dir)
    if not rows:
        write_json(output_dir / "missing_inputs.json", {"reason": "Empty summary; no figure generated."})
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["task"], row["model"]), []).append(row)
    created, captions, plot_data = [], [], []
    for (task, model), values in sorted(groups.items()):
        units = {row["cost_unit"] for row in values}
        if len(units) != 1:
            raise ValueError(f"Cannot mix cost units in {task}/{model}: {units}")
        fig, ax = plt.subplots(figsize=(6.3, 3.4))
        for method in sorted({row["method"] for row in values}):
            selected = [row for row in values if row["method"] == method]
            selected.sort(key=lambda row: float(row[f"{cost_field}_mean"]))
            x = np.asarray([float(row[f"{cost_field}_mean"]) for row in selected])
            y = np.asarray([float(row["win_rate_mean"]) for row in selected])
            low = y - np.asarray([float(row["win_rate_min"]) for row in selected])
            high = np.asarray([float(row["win_rate_max"]) for row in selected]) - y
            color = METHOD_COLORS.get(method, "#4C78A8")
            ax.errorbar(x, y, yerr=[low, high], marker="o", capsize=3, label=method,
                        color=color, linewidth=1.8, markersize=5.5, markeredgewidth=0.8)
            for row in selected:
                plot_data.append({"task": task, "model": model, "method": method, "budget_id": row["budget_id"], "cost_field": cost_field, "cost_mean": row[f"{cost_field}_mean"], "cost_unit": row["cost_unit"], "win_rate_mean": row["win_rate_mean"], "win_rate_min": row["win_rate_min"], "win_rate_max": row["win_rate_max"], "n_seeds": row["n_seeds"]})
        if (x > 0).all():
            ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel(f"Measured {cost_field.replace('_', ' ')} ({next(iter(units))})")
        ax.set_ylabel("Win rate vs. reference")
        ax.set_title(f"{task} / {model}")
        _style_axis(ax)
        ax.legend(fontsize=8)
        stem = output_dir / f"cost_quality_{_safe(task)}_{_safe(model)}_{cost_field}"
        _save_figure(fig, stem)
        plt.close(fig)
        created.append(str(stem) + ".png")
        captions.append(f"{stem.name}: measured {cost_field} versus win rate; points are seed means and bars are observed min–max ranges, not confidence intervals.")
    write_csv(output_dir / f"{cost_field}_plot_data.csv", plot_data)
    (output_dir / f"{cost_field}_captions.txt").write_text("\n".join(captions) + "\n", encoding="utf-8")
    return created


def plot_reliability(calibrator_path: str | Path, output_dir: str | Path) -> list[str]:
    payload = read_json(calibrator_path)
    output_dir = Path(output_dir)
    metrics = payload.get("training_metrics", {})
    if not metrics:
        write_json(output_dir / "missing_inputs.json", {"reason": "No measured calibration metrics; no figure generated."})
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    created = []
    for judge, report in sorted(metrics.items()):
        bins = report.get("reliability", [])
        if not bins:
            continue
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot([0, 1], [0, 1], ":", color="gray", label="Perfect calibration")
        ax.plot([b["mean_prediction"] for b in bins], [b["observed_frequency"] for b in bins], "o-", label="Observed")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Calibrated preference probability", ylabel="Historical human frequency", title=judge)
        _style_axis(ax)
        ax.legend()
        stem = output_dir / f"reliability_{_safe(judge)}"
        _save_figure(fig, stem)
        plt.close(fig)
        created.append(str(stem) + ".png")
    return created


def _safe(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value)
