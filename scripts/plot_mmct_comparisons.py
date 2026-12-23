import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TASK_LABELS = {
    "eform": "Formation energy",
    "log_kvrh": "Bulk modulus",
    "log_gvrh": "Shear modulus",
    "dielectric": "Refractive index",
    "bandgap": "Band gap",
    "phonons": "Phonons",
}
TASK_ORDER = ["eform", "log_kvrh", "log_gvrh", "dielectric", "bandgap", "phonons"]

MODALITY_TITLES = {
    "comp": "comp",
    "sg": "SG",
    "lp": "LP",
    "wk": "WK",
    "geo": "GEO",
}


def get_plot_title(records: list[dict]) -> str:
    modalities = ["comp"]
    stem_text = " ".join(record["stem"] for record in records).lower()
    stem_text = stem_text.replace("_", " ").replace("+", " ")
    for keyword in ("sg", "lp", "wk", "geo"):
        if f" {keyword} " in f" {stem_text} ":
            modalities.append(keyword)

    title_parts = [MODALITY_TITLES.get(modality, modality.upper()) for modality in modalities]
    return "MMCT " + " + ".join(title_parts)


def parse_result_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    stem = path.stem

    values = {}
    for task, text in data.items():
        parts = text.split(" ± ")
        mean = float(parts[0])
        std = float(parts[1]) if len(parts) == 2 else None
        values[task] = (mean, std)

    normalization = "No normalization" if "no_norm" in stem else "Layer norm"
    if "attention_global_cls_avg" in stem:
        attention = "CLS avg"
    elif "attention_global_cls_use_token_no_avg" in stem:
        attention = "CLS token, no avg"
    elif "attention_global_wo_cls" in stem:
        attention = "Positional embedding"
    else:
        attention = "No attention"

    return {
        "stem": stem,
        "attention": attention,
        "normalization": normalization,
        "label": f"{attention} / {normalization}",
        "values": values,
    }


def format_metric(mean: float, std: float | None) -> str:
    if abs(mean) >= 100:
        mean_text = f"{mean:.1f}"
        std_text = f"{std:.1f}" if std is not None else None
    elif abs(mean) >= 1:
        mean_text = f"{mean:.3f}"
        std_text = f"{std:.3f}" if std is not None else None
    else:
        mean_text = f"{mean:.4f}"
        std_text = f"{std:.4f}" if std is not None else None

    if std_text is not None:
        return f"{mean_text} ± {std_text}"
    return mean_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("normalized", type=Path)
    parser.add_argument("unnormalized", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    records = []
    for folder in (args.normalized, args.unnormalized):
        for path in sorted(folder.glob("*.txt")):
            records.append(parse_result_file(path))

    gaps = np.full((len(records), len(TASK_ORDER)), np.nan)
    for column, task in enumerate(TASK_ORDER):
        present = [record for record in records if task in record["values"]]
        best = min(record["values"][task][0] for record in present)
        for row, record in enumerate(records):
            if task in record["values"]:
                mean = record["values"][task][0]
                gaps[row, column] = (mean - best) / best * 100

    mean_gaps = np.nanmean(gaps, axis=1)
    std_across_tasks = np.nanstd(gaps, axis=1, ddof=1)
    rank_order = np.argsort(mean_gaps)
    records = [records[index] for index in rank_order]
    gaps = gaps[rank_order]
    mean_gaps = mean_gaps[rank_order]
    std_across_tasks = std_across_tasks[rank_order]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig = plt.figure(figsize=(18.5, 9.0), layout=None)
    grid = fig.add_gridspec(1, 2, width_ratios=(2.15, 1.25), wspace=0.20)
    ax_heat = fig.add_subplot(grid[0])
    ax_rank = fig.add_subplot(grid[1])

    vmax = max(1.0, float(np.nanmax(gaps)))
    image = ax_heat.imshow(gaps, cmap="RdYlGn_r", vmin=0, vmax=vmax, aspect="auto")
    ax_heat.set_xticks(range(len(TASK_ORDER)), [TASK_LABELS[task] for task in TASK_ORDER], rotation=30, ha="right")
    ax_heat.set_yticks(range(len(records)), [record["label"] for record in records])
    ax_heat.set_xticks(np.arange(-0.5, len(TASK_ORDER), 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, len(records), 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=1.5)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    ax_heat.set_title("Test metric, standard deviation, and percent above best", pad=10)
    ax_heat.set_xlabel("Lower gap is better")

    threshold = vmax * 0.58
    for row, record in enumerate(records):
        for column, task in enumerate(TASK_ORDER):
            if task not in record["values"]:
                continue
            mean, std = record["values"][task]
            text = f"{format_metric(mean, std)}\n+{gaps[row, column]:.1f}%"
            ax_heat.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                fontsize=8.2,
                color="white" if gaps[row, column] > threshold else "#202020",
            )

    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.035, pad=0.025)
    colorbar.set_label("Percent above task best (%)")

    colors = ["#3A7D44" if gap == mean_gaps.min() else "#7A95A8" for gap in mean_gaps]
    y_positions = np.arange(len(records))
    ax_rank.barh(
        y_positions,
        mean_gaps,
        xerr=std_across_tasks,
        height=0.68,
        color=colors,
        edgecolor="#1F2933",
        linewidth=0.7,
        capsize=3,
    )
    ax_rank.set_yticks(y_positions, [record["label"] for record in records])
    ax_rank.tick_params(axis="y", labelsize=8.5, pad=8, labelleft=False, labelright=True)
    ax_rank.invert_yaxis()
    ax_rank.set_xlabel("Average percent above task best (%)")
    ax_rank.set_title("Overall ranking", pad=10)
    ax_rank.grid(axis="x", color="#D9DEE3", linewidth=0.8)
    ax_rank.set_axisbelow(True)
    ax_rank.axvline(0, color="#1F2933", linewidth=1)
    ranking_max = float(np.nanmax(mean_gaps + std_across_tasks))
    ax_rank.set_xlim(left=0, right=max(ranking_max * 1.25, 25.0))

    for y, (mean, std) in zip(y_positions, zip(mean_gaps, std_across_tasks)):
        ax_rank.text(
            mean + max(ranking_max * 0.018, 0.5),
            y - 0.30,
            f"{mean:.1f}% ± {std:.1f}",
            ha="left",
            va="top",
            fontsize=8,
            color="#202020",
            clip_on=False,
        )


    fig.text(
        0.5,
        0.975,
        get_plot_title(records),
        ha="center",
        va="top",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.945,
        "Test evaluation across six MatBench tasks",
        ha="center",
        va="top",
        fontsize=13,
    )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.10, top=0.84)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")

    if args.output.suffix.lower() == ".png":
        fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")

    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
