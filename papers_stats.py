#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import matplotlib

# For good portatbility, use agg backend as it doesn't require an actual GUI for
# plotting so the script will work on a cluster or remote connection.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats


def save_citations_boxplot_by_year(
    years: pd.Series,
    citations: pd.Series,
    output_path: Path,
) -> None:
    """Save a box plot of citations per paper for each year, colored by venue, as a PDF.

    One box per publication year, colored by the venue the year belongs to.
    Years with no citation count or in no venue range are skipped. The y axis is
    symmetric-log so zero-citation papers and the long tail both stay visible.
    """
    # (venue, first year, last year, [r, g, b] with values in 0-255), years inclusive.
    # The two IET ranges are separate on purpose.
    # Color selections are based on the cover of the proceedings/journal so red-ish for
    # Spring LNCS, purple-ish for HTL, and green-ish for CMBB.
    venues = [
        ("Springer LNCS", 2010, 2015, [157, 39, 52]),
        ("IET Healthc Technol Lett", 2017, 2019, [73, 30, 86]),
        ("Comput Methods Biomech Biomed Eng Imaging Vis", 2020, 2022, [108, 183, 103]),
        ("IET Healthc Technol Lett", 2023, 2025, [73, 30, 86]),
    ]
    data = pd.DataFrame({"year": years, "citations": citations}).dropna()
    if data.empty:
        raise ValueError("No papers with a citation count were found")

    fig, ax = plt.subplots(figsize=(11, 5))
    legend_handles = []
    position = 0
    tick_positions, tick_labels = [], []
    for venue, first, last, rgb in venues:
        color = [v / 255 for v in rgb]  # matplotlib expects 0-1
        for year in range(first, last + 1):
            year_citations = data.loc[data["year"] == year, "citations"]
            if year_citations.empty:
                continue
            ax.boxplot(
                year_citations,
                positions=[position],
                widths=0.6,
                patch_artist=True,
                boxprops={"facecolor": color},
                medianprops={"color": "black"},
                flierprops={"markersize": 3},
            )
            tick_positions.append(position)
            tick_labels.append(str(year))
            position += 1
        legend_handles.append(Patch(facecolor=color, label=f"{venue} ({first}-{last})"))
        position += 1  # gap between venues

    # linear scale up to linthresh which is 1 for citations and afterwards logarithmic
    # can't do all lograithmic because it isn't defined for papers with zero citations
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Citations per paper (log scale)")
    ax.legend(handles=legend_handles, loc="upper right", fontsize="x-small")
    fig.tight_layout()
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def write_venue_citation_stats(
    years: pd.Series, citations: pd.Series, stats_path: Path
) -> None:
    """Append mean (std) of citations per venue and pairwise tests between all four venues to `stats_path`.

    Tests the hypothesis HTL > Comput Methods > LNCS with one-sided Mann-Whitney U
    tests (citation counts are heavily skewed, so a rank test is used), plus a
    two-sided test between the two HTL periods, preceded by a Kruskal-Wallis test
    across all four groups. The pairwise p-values are Holm corrected. Citations grow
    with paper age, so older venues are favored by construction; read the results
    with that in mind.
    """
    venues = {
        "LNCS 2010-2015": (2010, 2015),
        "HTL 2017-2019": (2017, 2019),
        "CMBBE 2020-2022": (2020, 2022),
        "HTL 2023-2025": (2023, 2025),
    }
    data = pd.DataFrame({"year": years, "citations": citations}).dropna()
    groups = {
        name: data.loc[data["year"].between(first, last), "citations"]
        for name, (first, last) in venues.items()
    }

    lines = ["Citations per paper by venue"]
    for name, values in groups.items():
        lines.append(
            f"  {name}: n={len(values)}, mean (std) = {values.mean():.1f} ({values.std():.1f}), median = {values.median():.1f}"
        )

    h, p = stats.kruskal(*groups.values())
    lines.append(f"\nKruskal-Wallis across all four venues: H={h:.2f}, p={p:.3g}")

    # (first venue, second venue, alternative). The HTL-vs-HTL pair has no expected
    # direction, so it is two-sided; the rest test "first has more citations".
    comparisons = [
        ("HTL 2017-2019", "CMBBE 2020-2022", "greater"),
        ("HTL 2023-2025", "CMBBE 2020-2022", "greater"),
        ("CMBBE 2020-2022", "LNCS 2010-2015", "greater"),
        ("HTL 2017-2019", "LNCS 2010-2015", "greater"),
        ("HTL 2023-2025", "LNCS 2010-2015", "greater"),
        ("HTL 2017-2019", "HTL 2023-2025", "two-sided"),
    ]
    raw_p = [
        stats.mannwhitneyu(groups[a], groups[b], alternative=alternative).pvalue
        for a, b, alternative in comparisons
    ]
    # Holm step-down correction
    order = sorted(range(len(raw_p)), key=raw_p.__getitem__)
    holm_p = [0.0] * len(raw_p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, raw_p[i] * (len(raw_p) - rank)))
        holm_p[i] = running_max

    lines.append("\nMann-Whitney U pairwise tests")
    for (a, b, alternative), p_raw, p_holm in zip(comparisons, raw_p, holm_p):
        relation = ">" if alternative == "greater" else "vs"
        lines.append(
            f"  {a} {relation} {b} ({alternative}): p={p_raw:.3g}, Holm-adjusted p={p_holm:.3g}"
        )
    with open(stats_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_countries_pie_chart(
    countries: pd.Series,
    output_path: Path,
    min_percent: float,
    stats_path: Path,
) -> None:
    """Save a pie chart of papers per country as a PDF.

    Each country is counted once per paper, however many authors list it.
    Countries below `min_percent` of the total are grouped into "Other".
    Also appends to `stats_path` how many papers (with a country listed) and distinct countries there are.
    """
    per_paper = (
        countries.dropna()
        .str.split(";")
        .apply(lambda cs: {c.strip() for c in cs if c.strip()})
    )
    counts = per_paper.explode().value_counts()
    if counts.empty:
        raise ValueError("No countries found in the provided series")
    with open(stats_path, "a", encoding="utf-8") as f:
        f.write(
            f"A total of {len(per_paper)} papers from {len(counts)} countries published.\n\n"
        )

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
    parser.add_argument("csv_file", help="input CSV with the papers.csv columns")
    parser.add_argument(
        "output_dir",
        help="existing directory all outputs (charts and publications_stats.txt) are written to",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        parser.error(f"output directory does not exist: {output_dir}")
    stats_path = output_dir / "publications_stats.txt"

    df = pd.read_csv(args.csv_file, encoding="utf-8-sig")
    # The citation column name embeds the lookup date, e.g. "citation count 12/24/2026"
    citation_col = next(c for c in df.columns if c.lower().startswith("citation count"))
    # "citation count 12/24/2026" -> "12_24_2026", safe to use in a filename
    lookup_date = re.sub(r"\W+", "_", citation_col[len("citation count"):]).strip("_")
    # The analysis functions append to the file. Ensure that each script run starts
    # with an empty file by opening it for writing and immediately closing it.
    open(stats_path, "w").close()
    save_countries_pie_chart(
        df["countries"],
        output_path=output_dir / "papers_per_country_piechart.pdf",
        min_percent=2,
        stats_path=stats_path,
    )
    save_citations_boxplot_by_year(
        df["year"],
        df[citation_col],
        output_path=output_dir
        / f"citations_by_year_boxplot_google_scholar_{lookup_date}.pdf",
    )
    write_venue_citation_stats(df["year"], df[citation_col], stats_path)


if __name__ == "__main__":
    main()
