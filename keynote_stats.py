#!/usr/bin/env python3
"""Summarize keynote talks: countries and presenter backgrounds."""

import argparse
from pathlib import Path

import matplotlib

# Agg doesn't need a GUI, so the script also works on a cluster or remote connection.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_keynote_summary(
    countries: pd.Series, backgrounds: pd.Series, stats_path: Path
) -> None:
    """Write the number of keynotes, countries and presenters per background to `stats_path`.

    Each row is one keynote. Multiple countries or presenters in a row can be
    separated with ';'. The file is overwritten.
    """
    unique_countries = {
        c.strip() for cs in countries.dropna().str.split(";") for c in cs if c.strip()
    }
    presenter_backgrounds = (
        backgrounds.dropna().str.split(";").explode().str.strip().str.lower()
    )
    technical = (presenter_backgrounds == "technical").sum()
    clinical = (presenter_backgrounds == "clinical").sum()

    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(
            f"A total of {len(countries)} keynotes from {len(unique_countries)} countries "
            f"were presented, by {technical} presenters with a technical background "
            f"and {clinical} with a clinical one.\n"
        )


def save_keynote_countries_pie_chart(
    countries: pd.Series, output_path: Path, min_percent: float
) -> None:
    """Save a pie chart of keynotes per country as a PDF.

    Each country is counted once per keynote. Countries below `min_percent` of
    the total are grouped into "Other".
    """
    per_keynote = (
        countries.dropna()
        .str.split(";")
        .apply(lambda cs: {c.strip() for c in cs if c.strip()})
    )
    counts = per_keynote.explode().value_counts()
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
    ax.pie(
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
        help="input CSV with the columns: talk title, year, authors, author background, institutions, countries",
    )
    parser.add_argument(
        "output_dir",
        help="existing directory all outputs (pie chart and keynote_stats.txt) are written to",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        parser.error(f"output directory does not exist: {output_dir}")

    df = pd.read_csv(args.csv_file, encoding="utf-8-sig")
    write_keynote_summary(
        df["countries"], df["author background"], output_dir / "keynote_stats.txt"
    )
    save_keynote_countries_pie_chart(
        df["countries"],
        output_path=output_dir / "keynote_per_country_piechart.pdf",
        min_percent=2,
    )


if __name__ == "__main__":
    main()
