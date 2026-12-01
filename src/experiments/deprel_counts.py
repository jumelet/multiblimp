"""Number of languages and minimal pairs per deprel, as a LaTeX table grouped by deprel type.

From a notebook (with ../src on the path):
  from experiments.deprel_counts import deprel_counts, to_latex
  counts = deprel_counts("/path/to/WORD_ORDER/final_pairs")
  print(to_latex(counts, pos=True))  # pos=True adds the parent/child POS columns
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from word_order.prediction_target import ALL_DEPRELS

# deprel types, as in the columns of the model results table
DEPREL_GROUPS = {
    "Core": ["nsubj", "obj", "iobj", "csubj", "ccomp", "xcomp"],
    "Non-Core": ["obl", "advcl", "advmod"],
    "Nominal": ["amod", "nummod", "nmod", "acl"],
    "Function": ["det", "aux", "cop", "case"],
}

# thin gray rule between deprel types
GROUP_RULE = r"\arrayrulecolor{gray!35}\specialrule{0.4pt}{2pt}{2pt}\arrayrulecolor{black}"


def deprel_counts(pair_dir) -> pd.DataFrame:
    """One row per (lang, deprel) in pair_dir/{deprel}/{Language}.parquet, with its number of pairs.

    Only reads the parquet metadata, so this is fast. Columns: group, deprel, lang, n_pairs.
    """
    deprel2group = {d: g for g, ds in DEPREL_GROUPS.items() for d in ds}
    rows = []
    for deprel_dir in sorted(p for p in Path(pair_dir).iterdir() if p.is_dir()):
        for f in deprel_dir.glob("*.parquet"):
            n = pq.ParquetFile(f).metadata.num_rows
            if n > 0:
                rows.append((deprel2group.get(deprel_dir.name, "Other"), deprel_dir.name, f.stem, n))
    return pd.DataFrame(rows, columns=["group", "deprel", "lang", "n_pairs"])


POS_ABBREV = {"VERB": "V", "NOUN": "N"}


def _pos(tags) -> str:
    """UPOS tags in small caps, VERB/NOUN shortened, e.g. ["NOUN", "PRON"] -> \\textsc{n/pron}."""
    tags = [tags] if isinstance(tags, str) else tags
    return rf"\textsc{{{'/'.join(POS_ABBREV.get(t, t) for t in tags).lower()}}}"


def to_latex(counts: pd.DataFrame, caption: str = "", label: str = "tab:deprel-counts", pos: bool = False,
             tabcolsep: str | None = "4pt", resize: bool | None = None) -> str:
    """LaTeX table of #languages and #pairs per deprel, deprels sorted by #pairs within each type.

    With pos=True, also adds the parent and child POS each deprel is restricted to (ALL_DEPRELS).
    tabcolsep sets the column separation (LaTeX default 6pt); None keeps the default.
    resize wraps the tabular in resizebox{columnwidth}{!}{...}; by default only with pos=True,
    as it also scales a narrow table up to the column width.

    The total row counts unique languages, not the sum over deprels. Needs booktabs, multirow
    and colortbl (for the gray rules between deprel types).
    """
    resize = pos if resize is None else resize
    per_deprel = counts.groupby(["group", "deprel"]).agg(n_langs=("lang", "nunique"), n_pairs=("n_pairs", "sum"))
    groups = [g for g in [*DEPREL_GROUPS, "Other"] if g in per_deprel.index.get_level_values("group")]
    deprel2pos = {d: f"{_pos(head)} & {_pos(child)} & " for d, head, child in ALL_DEPRELS}

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        *([rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else []),
        *([r"\resizebox{\columnwidth}{!}{%"] if resize else []),
        r"\begin{tabular}{llllrr}" if pos else r"\begin{tabular}{llrr}",
        r"\textbf{Type} & \textbf{Deprel} & "
        + (r"\textbf{Parent} & \textbf{Child} & " if pos else "")
        + r"\textbf{\#Langs} & \textbf{\#Pairs} \\",
        r"\midrule",
    ]
    for i, group in enumerate(groups):
        rows = per_deprel.loc[group].sort_values("n_pairs", ascending=False)
        for j, (deprel, row) in enumerate(rows.iterrows()):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{{group}}}" if j == 0 else ""
            pos_cols = deprel2pos.get(deprel, " & & ") if pos else ""
            n_pairs = f"{row.n_pairs:,}".replace(",", "{,}")
            lines.append(rf"{first} & \texttt{{{deprel}}} & {pos_cols}{row.n_langs} & {n_pairs} \\")
        if i < len(groups) - 1:
            lines.append(GROUP_RULE)
    lines += [
        r"\midrule",
        rf"\multicolumn{{{4 if pos else 2}}}{{l}}{{Total}} & {counts.lang.nunique()} & {counts.n_pairs.sum():,} \\".replace(",", "{,}"),
        r"\end{tabular}%" if resize else r"\end{tabular}",
        *(["}"] if resize else []),
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)
