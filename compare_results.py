"""Compare task results from two experiment folders with a normalized heatmap.

Each folder should contain JSON-formatted .txt files. The folder name is used
as the experiment-set label, and each filename stem is used as the result label.

Example:
    uv run python compare_results.py results/baseline results/new -o comparison.png

Heatmap values show each file's percent error above the best result for that
task among both folders. Cell annotations show that gap and, when available,
the file's reported standard deviation as a percent of the task's best result.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TASK_LABELS = {
    "eform": "Formation energy",
    "log_kvrh": "Bulk modulus",
    "log_gvrh": "Shear modulus",
    "dielectric": "Dielectric",
    "bandgap": "Band gap",
    "phonons": "Phonons",
}
TASK_ORDER = list(TASK_LABELS)


@dataclass(frozen=True)
class ResultFile:
    set_name: str
    label: str
    path: Path
    values: dict[str, tuple[float, float | None]]


def parse_value(value: object, path: Path, task: str) -> tuple[float, float | None]:
    if isinstance(value, bool):
        raise ValueError(f"{path}: result for {task!r} must be a number or 'mean ± std'")
    if isinstance(value, (int, float)):
        mean, std = float(value), None
    elif isinstance(value, str):
        separator = "±" if "±" in value else "+/-" if "+/-" in value else None
        if separator is None:
            try:
                mean, std = float(value), None
            except ValueError as exc:
                raise ValueError(
                    f"{path}: result for {task!r} must be a number or 'mean ± std'"
                ) from exc
        else:
            parts = value.split(separator)
            if len(parts) != 2:
                raise ValueError(f"{path}: invalid result for {task!r}: {value!r}")
            try:
                mean, std = float(parts[0]), float(parts[1])
            except ValueError as exc:
                raise ValueError(f"{path}: invalid result for {task!r}: {value!r}") from exc
    else:
        raise ValueError(f"{path}: result for {task!r} must be a number or 'mean ± std'")

    if not math.isfinite(mean) or (std is not None and not math.isfinite(std)):
        raise ValueError(f"{path}: result for {task!r} must be finite")
    if mean <= 0:
        raise ValueError(
            f"{path}: result for {task!r} must be positive for percent normalization"
        )
    if std is not None and std < 0:
        raise ValueError(f"{path}: standard deviation for {task!r} cannot be negative")
    return mean, std


def load_folder(folder: Path) -> list[ResultFile]:
    folder = folder.resolve()
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")

    paths = sorted(path for path in folder.glob("*.txt") if path.is_file())
    if not paths:
        raise ValueError(f"No .txt result files found in {folder}")

    results = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read JSON results from {path}: {exc}") from exc
        if not isinstance(data, dict) or not data:
            raise ValueError(f"{path}: expected a non-empty JSON object of task results")

        values = {}
        for task, value in data.items():
            if not isinstance(task, str):
                raise ValueError(f"{path}: task names must be strings")
            values[task] = parse_value(value, path, task)
        results.append(
            ResultFile(folder.name, path.stem, path, values)
        )
    return results


def ordered_tasks(results: list[ResultFile]) -> list[str]:
    tasks = {task for result in results for task in result.values}
    return [task for task in TASK_ORDER if task in tasks] + sorted(tasks - set(TASK_ORDER))


def normalize_results(
    results: list[ResultFile], tasks: list[str]
) -> tuple[list[list[float | None]], list[list[float | None]]]:
    gaps = [[None for _ in tasks] for _ in results]
    spreads = [[None for _ in tasks] for _ in results]

    for column, task in enumerate(tasks):
        means = [
            result.values[task][0]
            for result in results
            if task in result.values
        ]
        best = min(means)
        for row, result in enumerate(results):
            if task not in result.values:
                continue
            mean, std = result.values[task]
            gaps[row][column] = (mean - best) / best * 100
            if std is not None:
                spreads[row][column] = std / best * 100
    return gaps, spreads


def plot_comparison(
    results: list[ResultFile],
    output: Path,
) -> None:
    tasks = ordered_tasks(results)
    gaps, spreads = normalize_results(results, tasks)
    matrix = np.ma.masked_invalid(
        np.array(
            [[np.nan if value is None else value for value in row] for row in gaps],
            dtype=float,
        )
    )
    max_gap = float(matrix.max()) if matrix.count() else 0.0
    vmax = max(max_gap, 1.0)
    height = max(4.0, 0.42 * len(results) + 1.8)
    width = max(9.0, 1.45 * len(tasks) + 4.5)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdYlGn_r",
        vmin=0,
        vmax=vmax,
        interpolation="none",
    )

    labels = [f"{result.set_name} / {result.label}" for result in results]
    ax.set_yticks(range(len(results)), labels=labels)
    ax.set_xticks(
        range(len(tasks)),
        labels=[TASK_LABELS.get(task, task.replace("_", " ").title()) for task in tasks],
    )
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
    ax.set_title(
        "Alex's Idea - Normalzation vs No Normalization\n"
        "Cell: percent above best result for that task; ± is reported std, normalized "
        "to that task's best",
        pad=22,
    )
    ax.set_xticks(np.arange(-0.5, len(tasks), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(results), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    previous_set = results[0].set_name
    for row, result in enumerate(results):
        if row and result.set_name != previous_set:
            ax.axhline(row - 0.5, color="black", linewidth=2)
        previous_set = result.set_name
        for column, task in enumerate(tasks):
            gap = gaps[row][column]
            if gap is None:
                continue
            spread = spreads[row][column]
            annotation = f"{gap:.1f}%"
            if spread is not None:
                annotation += f"\n±{spread:.1f}%"
            color = "white" if gap > vmax * 0.58 else "black"
            ax.text(column, row, annotation, ha="center", va="center", color=color, fontsize=9)

    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Mean error above best result for task (%) — lower is better")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder_x", type=Path, help="first experiment folder")
    parser.add_argument("folder_y", type=Path, help="second experiment folder")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("comparison.png"),
        help="output image path (default: comparison.png)",
    )
    args = parser.parse_args()

    try:
        results = load_folder(args.folder_x) + load_folder(args.folder_y)
        plot_comparison(results, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
