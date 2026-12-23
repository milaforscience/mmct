"""Generate a Table 2 style table from a JSON results file.

Usage: .venv/bin/python generate_result_table.py benchmark_test.txt
Values may be numbers or strings such as "0.361 ± 0.068".
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def format_value(value):
    if isinstance(value, str) and "±" in value:
        mean, std = value.split("±")
        return f"{float(mean):.3f} ± {float(std):.3f}"
    return f"{float(value):.3f}"


def table_heading(results_path):
    stem = results_path.stem
    if stem.startswith("benchmark_") and stem.endswith("_test"):
        components = stem[len("benchmark_"):-len("_test")].split("_")
        components = [component.upper() for component in components if component]
        return "MMCT Comp" + (" + " + " + ".join(components) if components else " only")
    return stem


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path,
                        default=project_dir / "benchmark_test.txt")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    output = args.output or project_dir / "figures" / f"Table2_{args.results.stem}.png"

    task_labels = {
        "eform": "MP Formation energy",
        "log_kvrh": "Bulk modulus (log10)",
        "log_gvrh": "Shear modulus (log10)",
        "dielectric": "Refractive index",
        "bandgap": "MP Band gap",
        "perovskites": "Castelli perovskites",
        "phonons": "Phonon peak",
    }
    results = {
        task_labels.get(task, task): value
        for task, value in json.loads(args.results.read_text(encoding="utf-8")).items()
    }
    # Preserve Table 2's row order, including only properties with results.
    reference_order = [
        "Steels yield", "MP Formation energy", "Bulk modulus (log10)",
        "DFT Exfoliation energy", "Shear modulus (log10)", "Refractive index",
        "Experimental band gap", "MP Band gap", "Castelli perovskites",
        "Phonon peak",
    ]
    properties = [name for name in reference_order if name in results]
    properties += [name for name in results if name not in reference_order]
    if not properties:
        parser.error("The results file contains no properties.")
    rows = [[name, format_value(results[name])] for name in properties]

    fig, ax = plt.subplots(figsize=(14, 0.48 * (len(rows) + 1)))
    ax.set_axis_off()
    fig.suptitle(table_heading(args.results), fontsize=24, fontweight="bold", y=0.97)
    table = ax.table(
        cellText=rows,
        colLabels=["MatBench Properties", "CrabNet"],
        colWidths=[0.75, 0.25],
        cellLoc="center",
        bbox=[0.01, 0.02, 0.98, 0.96],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(20)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(1.2)
        cell.set_facecolor("#eff0f2" if row > 0 and column == 1 else "white")
        if row > 0 and column == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.025

    fig.subplots_adjust(left=0, right=1, top=0.88, bottom=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
