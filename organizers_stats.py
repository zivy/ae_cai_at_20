#!/usr/bin/env python3
"""Summarize workshop organizers: unique organizers, workshops per organizer and countries."""

import argparse
from pathlib import Path

import matplotlib

# Agg doesn't need a GUI, so the script also works on a cluster or remote connection.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_organizers_summary(
    years: pd.Series, organizers: pd.Series, stats_path: Path
) -> None:
    """Write the number of unique organizers and workshops organized by each to `stats_path`.

    Each row is one workshop, with the organizers separated by ';'. An organizer
    is counted once per row. The file is overwritten.
    """
    per_workshop = (
        organizers.dropna()
        .str.split(";")
        .apply(lambda os: {o.strip() for o in os if o.strip()})
    )
    counts = per_workshop.explode().value_counts()
    if counts.empty:
        raise ValueError("No organizers found in the provided series")
    # most workshops first, ties in alphabetical order
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")

    lines = [
        f"A total of {len(counts)} unique organizers over {len(per_workshop)} workshops "
        f"({years.min()}-{years.max()}).\n",
        "Workshops organized per organizer:",
    ]
    lines += [f"  {name}: {n}" for name, n in counts.items()]
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_organizers_countries_pie_chart(
    countries: pd.Series, output_path: Path, min_percent: float
) -> None:
    """Save a pie chart of workshops per organizer country as a PDF.

    Each country is counted once per workshop, however many organizers list it.
    Countries below `min_percent` of the total are grouped into "Other".
    """
    per_workshop = (
        countries.dropna()
        .str.split(";")
        .apply(lambda cs: {c.strip() for c in cs if c.strip()})
    )
    counts = per_workshop.explode().value_counts()
    if counts.empty:
        raise ValueError("No countries found in the provided series")

    small = counts[counts / counts.sum() * 100 < min_percent]
    grouped = len(small) > 1
    if grouped:
        counts = pd.concat(
            [counts.drop(small.index), pd.Series({"Other": small.sum()})]
        )
        counts = counts.sort_values(ascending=False, kind="stable")
        # keep "Other" last
        counts = pd.concat([counts.drop("Other"), counts[["Other"]]])

    fig, ax = plt.subplots(figsize=(9, 9))
    _, label_texts, _ = ax.pie(
        counts.values,
        labels=[
            (
                f"Other <{min_percent:g}% ({n})"
                if grouped and c == "Other"
                else f"{c} ({n})"
            )
            for c, n in counts.items()
        ],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        pctdistance=0.8,
        wedgeprops={"edgecolor": "white"},
    )
    ax.axis("equal")
    # Labels of narrow neighboring slices can overlap, so shift the later label to the right.
    fig.canvas.draw()
    to_data = ax.transData.inverted()
    for previous, current in zip(label_texts, label_texts[1:]):
        previous_box = previous.get_window_extent()
        current_box = current.get_window_extent()
        if previous_box.overlaps(current_box):
            overlap_px = previous_box.x1 - current_box.x0 + 4  # 4 px of padding
            shift = to_data.transform((overlap_px, 0))[0] - to_data.transform((0, 0))[0]
            x, y = current.get_position()
            current.set_position((x + shift, y))
    if grouped:
        other_list = "\n".join(f"{c} ({n})" for c, n in small.items())
        ax.text(
            1.15,
            0.5,
            f"Other:\n{other_list}",
            transform=ax.transAxes,
            va="center",
            ha="left",
        )
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_file",
        help="input CSV with the columns: year, organizers, institutions, countries",
    )
    parser.add_argument(
        "output_dir",
        help="existing directory all outputs (pie chart and organizers_stats.txt) are written to",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        parser.error(f"output directory does not exist: {output_dir}")

    df = pd.read_csv(args.csv_file, encoding="utf-8-sig")
    write_organizers_summary(
        df["year"], df["organizers"], output_dir / "organizers_stats.txt"
    )
    save_organizers_countries_pie_chart(
        df["countries"],
        output_path=output_dir / "organizers_by_country_piechart.pdf",
        min_percent=2,
    )


if __name__ == "__main__":
    main()
