"""Plot development-cohort repeat-purchase rates."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


FIGURE_PATH = Path(__file__).resolve().parents[1] / "results" / "figures" / "repeat_purchase_rates.png"


def save_repeat_purchase_figure(cohorts, recency, path=FIGURE_PATH):
    fig, (monthly_ax, recency_ax) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    month_labels = cohorts.index.strftime("%b")
    monthly_ax.plot(month_labels, cohorts["repeat_rate"], color="#176567", marker="o", linewidth=2)
    monthly_ax.set(title="By scoring month", xlabel="2011 scoring month", ylabel="Returned within 30 days")

    bars = recency_ax.bar(recency.index.astype(str), recency["repeat_rate"], color="#176567")
    recency_ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in recency["repeat_rate"]], padding=3)
    recency_ax.set(title="By time since last order", xlabel="Days since last order")

    limit = min(1, max(cohorts["repeat_rate"].max(), recency["repeat_rate"].max()) + 0.10)
    for ax in (monthly_ax, recency_ax):
        ax.set_ylim(0, limit)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#dfe5e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("30-day repeat purchases · development cohorts", fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path
