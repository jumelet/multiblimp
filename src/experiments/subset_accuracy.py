"""Accuracy of the largest model per family on subsets of the word order pairs, as a LaTeX table.

Subsets: deprel groups (core, non-core, nominal, function), extinct languages and speaker
tertiles of the living languages (low, mid, high; speaker numbers from LinguaMeta), regions
(the 24 official EU languages, the other languages of Europe, the Glottolog macro-areas Africa and the Americas, and W+C, S and E+SE
Asia by country; living languages only), and all.
Accuracy is computed per (lang, deprel), averaged per language, then over the languages of
the subset, so every language counts equally whatever its number of pairs.

Example (from the repo root):
  python scripts/word_order/subset_accuracy.py --scores_dir word_order_v2.19_scores \\
      --latex_out subset_accuracy.tex --heatmap_out subset_accuracy.pdf

From a notebook that already has the scores (columns model, lang, deprel, doc_id, correct):
  table, n_langs = build_table(scores)
  print(to_latex(table, n_langs))

The column groups are chosen with subsets (any of "deprel", "speakers", "region"; default
speakers and region). Models scored through an API (results of eval_lm/google_api.py, loaded with
load_api_scores) are added as api_scores: they go at the top, under the name and size given in
API_MODELS (e.g. "Flash-Lite"), separated from the other models by a gray rule. The Mode column
says how a model was evaluated: by log-probabilities (D, direct) or by asking which sentence is
grammatical, with or without the name of the language in the prompt (μ-L, μ-NL).
"""

import argparse
import os
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src"))
from experiments.deprel_counts import DEPREL_GROUPS
from experiments.languages import glottolog_field, language_names, load_glottolog
from experiments.speakers import speaker_numbers

# family per model name prefix
FAMILIES = {
    "gemma-3-": "Gemma 3", "Apertus-": "Apertus", "gemma-4-": "Gemma 4", "Meta-Llama-3-": "Llama 3", "Llama-4-": "Llama 4",
    "Olmo-3": "OLMo 3", "EuroLLM-": "EuroLLM", "Ministral-3-": "Ministral 3", "salamandra-": "Salamandra",
    "aya-expanse-": "Aya Expanse", "tiny-aya-": "Tiny Aya", "Qwen3.6-": "Qwen 3.6",
}
# Tiny Aya's instruct counterpart of tiny-aya-base is the global model; the regional ones are left out
SKIP_MODELS = {"tiny-aya-earth", "tiny-aya-fire", "tiny-aya-water"}
# Models whose name doesn't mark them as instruction-tuned
INSTRUCT_MODELS = {"aya-expanse-8b", "aya-expanse-32b", "tiny-aya-global", "tiny-aya-earth", "tiny-aya-fire", "tiny-aya-water"}
# Sizes of models whose name doesn't include them, by name prefix
KNOWN_PARAMS_B = {"tiny-aya-": 3.35}

# column groups of the table, left to right
# the 24 official languages of the EU
EU_LANGS = {"bul", "hrv", "ces", "dan", "nld", "eng", "est", "fin", "fra", "deu", "ell", "hun",
            "gle", "ita", "lav", "lit", "mlt", "pol", "por", "ron", "slk", "slv", "spa", "swe"}
# the other living languages of Europe: minority languages of EU countries, languages of non-EU
# countries, and the Uralic languages of European Russia (Tatar is left to Asia)
OTHER_EUROPE_LANGS = {
    "eus", "cat", "glg", "oci", "bre", "cym", "srd", "scn", "nap", "lij", "bar", "nds", "ltz", "hsb", "qpm", "rup",
    "yid", "sme", "sms",
    "nob", "nno", "isl", "fao", "gsw", "gla", "glv", "sqi", "srp", "mkd", "rus", "ukr", "bel",
    "myv", "mdf", "kpv", "koi", "krl", "olo", "vep", "tat",
    # extinct languages of Europe: only used by the map, as the table's regions have living languages only
    "lat", "grc", "chu", "got", "non", "fro", "frm", "pro", "orv", "xum",
}
# Asian regions, by country (Glottolog has no regions below its macro-areas; all Eurasia)
ASIA_LANGS = {
    # Anatolia, the Caucasus, the Levant, Mesopotamia and Iran
    "W+C Asia": {"tur", "ota", "aze", "fas", "kmr", "ckb", "sdh", "zza", "hye", "hyw", "xcl", "axm", "kat", "oge",
                 "Middle Georgian", "lzz", "abk", "heb", "hbo", "arb", "apc", "aii", "akk", "hit", "xpg", "cpg",
                 # Central Asia: Kazakhstan, Kyrgyzstan, Uzbekistan, Xinjiang (Uyghur, Xibe), and Old Turkish (Mongolia)
                 "kaz", "kir", "uzb", "uig", "sjo", "otk"},
    # India, Pakistan, Nepal, Sri Lanka, Bangladesh
    "S Asia": {"hin", "urd", "mar", "guj", "pan", "snd", "kas", "nep", "bho", "ory", "asm", "sin", "pus", "xnr",
               "mjl", "kfx", "tam", "tel", "mal", "brh", "ctn", "suan1234", "san", "pli"},
    # China, Japan, Korea, mainland Southeast Asia, and the Austronesian languages of Papunesia
    "E+SE Asia": {"zho", "yue", "wuu", "lzh", "txg", "jpn", "kor", "vie", "tha", "mnc",
                  "ind", "jav", "tgl", "ceb", "gor", "bgs",
                  # Buryat (Lake Baikal, Mongolic), next to Mongolia
                  "bua"},
}
# Glottolog macro-areas per region column
AREA_GROUPS = {"Africa": {"Africa"}, "Americas": {"North America", "South America"}}
# Macro-areas of languages Glottolog has no single one for: macrolanguages (Glottolog only codes
# their individual languages), codes it doesn't know, and English (listed in three macro-areas)
MACROAREA_OVERRIDES = {
    "aze": "Eurasia", "est": "Eurasia", "fas": "Eurasia", "srd": "Eurasia", "yid": "Eurasia", "zho": "Eurasia",
    "swa": "Africa", "qpm": "Eurasia", "Middle Georgian": "Eurasia", "eng": "Eurasia",
    # Central Siberian Yupik: Glottolog says Eurasia, but our treebank (UD_Yupik-SLI) is from St. Lawrence Island, Alaska
    "ess": "North America",
}

TABLE_GROUPS = [("Deprel", list(DEPREL_GROUPS)), ("Speakers", ["Extinct", "Low", "Mid", "High"]),
                ("Region", ["Americas", "Africa", "W+C Asia", "S Asia", "E+SE Asia", "non-EU", "EU"]), ("", ["All"])]
# the subsets argument of build_table: its names of the column groups (All is always shown)
SUBSETS = {"deprel": "Deprel", "speakers": "Speakers", "region": "Region"}
DEFAULT_SUBSETS = ("speakers", "region")
# models evaluated through an API: their table name and, as their number of parameters is
# unknown, the model variant in the size column
API_MODELS = {"gemini-3.6-flash": ("Gemini 3.6", "Flash"), "gemini-3.1-flash-lite": ("Gemini 3.1", "Flash-Lite")}
SIZE_COL = "Size"  # number of parameters in billions, or the API_MODELS size of API models
MODE_COL = "Mode"
DIRECT_MODE = "D"  # log-probabilities of the two sentences
META_MODES = {True: r"$\mu$-L", False: r"$\mu$-NL"}  # API models, by whether the prompt names the language
API_DIR = "api"  # subfolder of the scores directory with the results of API models
GRAY_RULE = r"\arrayrulecolor{gray!35}\specialrule{0.4pt}{2pt}{2pt}\arrayrulecolor{black}"
CMAP = "RdYlGn"  # cell colors
CLIM = (0.5, 1.0)  # accuracies at the two ends of the colormap (chance to perfect)
BEST_COL = "#best"  # optional last column: languages where the model is significantly the best
ALPHA = 0.1  # significance threshold of the McNemar test of BEST_COL
BEST_CMAP = "Greens"  # cell colors of BEST_COL, log-scaled from 0 to its highest count
LIGHTEN = 0.5  # share of white mixed into the cell colors, to keep black text readable


def model_info(model: str) -> dict:
    name = model.split("/")[-1]
    size = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)([mb])(?![a-z])", name, re.I)
    params = float(size.group(1)) / (1000 if size.group(2).lower() == "m" else 1) if size else None
    if params is None:
        params = next((p for prefix, p in KNOWN_PARAMS_B.items() if name.startswith(prefix)), None)
    instruct = bool(re.search(r"-(it|instruct|chat)\b", name, re.I)) or name in INSTRUCT_MODELS
    family = next((fam for prefix, fam in FAMILIES.items() if name.startswith(prefix)), None)
    return {"model": model, "name": name, "params_b": params, "instruct": instruct, "family": family}


def largest_per_family(models: list[str]) -> pd.DataFrame:
    """Largest model per family: the largest base model, or the largest instruct model if there is no base."""
    info = pd.DataFrame([model_info(m) for m in models]).set_index("model")
    info = info[~info.name.isin(SKIP_MODELS) & info.params_b.notna() & info.family.notna()]
    largest = info.sort_values(["instruct", "params_b"], ascending=[True, False]).drop_duplicates("family")
    largest["label"] = largest.family
    return largest


def load_scores(scores_dir: str, models: list[str]) -> pd.DataFrame:
    dfs = []
    for model in models:
        df = pd.read_parquet(Path(scores_dir) / f"{model.replace('/', '__')}.parquet")
        df["model"] = model
        dfs.append(df)
    scores = pd.concat(dfs, ignore_index=True)
    scores["correct"] = scores.sen_logprob > scores.swapped_sen_logprob
    return scores


def load_api_scores(api_dir: str) -> pd.DataFrame:
    """The results of all API models in api_dir (parquet files of eval_lm/google_api.py)."""
    columns = ["model", "lang", "deprel", "doc_id", "correct", "name_language"]
    paths = sorted(Path(api_dir).glob("*.parquet"))
    assert paths, f"No parquet files in {api_dir}"
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def macroareas(langs: list[str]) -> dict[str, str]:
    """Glottolog macro-area per language (by ISO 639-3 code or Glottocode), with MACROAREA_OVERRIDES."""
    glottolog = load_glottolog()
    by_iso, by_glottocode = glottolog_field("Macroarea")
    areas = {lang: MACROAREA_OVERRIDES.get(lang, by_iso.get(lang, by_glottocode.get(lang, ""))) for lang in langs}
    missing = [lang for lang, area in areas.items() if area not in set(glottolog.Macroarea) - {""} or ";" in area]
    assert not missing, f"No single macro-area for {missing}; add them to MACROAREA_OVERRIDES"
    return areas


def language_groups(langs: list[str]) -> dict[str, list[str]]:
    """Extinct languages, speaker tertiles of the living languages (from LinguaMeta), and regions
    (living languages only)."""
    info = speaker_numbers(langs)
    extinct = set(info.index[info.extinct])
    living = [lang for lang in langs if lang not in extinct]
    speakers = info.n_speakers[living].dropna()
    # tertiles of the living languages with a known number of speakers; living languages
    # without a known number (e.g. not in LinguaMeta) are added to the lowest tertile
    resource = pd.qcut(speakers, 3, labels=["Low", "Mid", "High"])
    unknown = [lang for lang in living if lang not in speakers.index]
    return {
        "Extinct": sorted(extinct),
        "Low": list(resource.index[resource == "Low"]) + unknown,
        "Mid": list(resource.index[resource == "Mid"]),
        "High": list(resource.index[resource == "High"]),
        # regions: living languages only, so they don't overlap with the Extinct column
        **{name: [lang for lang in group if lang not in extinct] for name, group in regions(langs).items()},
        "All": langs,
    }


def regions(langs: list[str]) -> dict[str, list[str]]:
    """The languages of each region column, extinct ones included."""
    areas = macroareas(langs)
    return {
        "EU": [lang for lang in langs if lang in EU_LANGS],
        "non-EU": [lang for lang in langs if lang in OTHER_EUROPE_LANGS],
        **{name: [lang for lang in langs if areas[lang] in group] for name, group in AREA_GROUPS.items()},
        **{name: [lang for lang in langs if lang in group] for name, group in ASIA_LANGS.items()},
    }


def subset_accuracy(scores: pd.DataFrame, lang_groups: dict[str, list[str]]) -> pd.DataFrame:
    """Macro accuracy per model (rows) and subset (columns)."""
    acc = scores.groupby(["model", "lang", "deprel"]).correct.mean().rename("acc").reset_index()

    def macro(df):
        return df.groupby(["model", "lang"]).acc.mean().groupby("model").mean()

    columns = {name: macro(acc[acc.deprel.isin(deprels)]) for name, deprels in DEPREL_GROUPS.items()}
    columns.update({name: macro(acc[acc.lang.isin(group)]) for name, group in lang_groups.items()})
    return pd.DataFrame(columns)


def significant_best(scores: pd.DataFrame, alpha: float = ALPHA) -> dict[str, list[str]]:
    """Per model, the languages where it is the best model and significantly better than the
    second-best one: an exact McNemar test on the item-level judgments, p < alpha. Models are ranked
    per language by their accuracy averaged over the deprels, as in the rest of the table."""
    correct = scores.set_index(["lang", "deprel", "doc_id", "model"]).correct.unstack("model")
    lang_acc = scores.groupby(["model", "lang", "deprel"]).correct.mean().groupby(["model", "lang"]).mean()
    best_langs = {model: [] for model in correct.columns}
    for lang, acc in lang_acc.unstack("model").iterrows():
        first, second = acc.nlargest(2).index
        items = correct.loc[lang]
        only_first = int((items[first] & ~items[second]).sum())
        only_second = int((~items[first] & items[second]).sum())
        n = only_first + only_second
        if n and binomtest(only_first, n, 0.5).pvalue < alpha:
            best_langs[first].append(lang)
    return best_langs


def table_groups(subsets=DEFAULT_SUBSETS) -> list[tuple[str, list[str]]]:
    """The column groups of TABLE_GROUPS for the given subsets, plus All."""
    unknown = set(subsets) - set(SUBSETS)
    assert not unknown, f"Unknown subsets {unknown}; choose from {list(SUBSETS)}"
    names = {SUBSETS[s] for s in subsets}
    return [(name, cs) for name, cs in TABLE_GROUPS if name in names or not name]


def build_table(scores: pd.DataFrame, significance: bool = False, subsets=DEFAULT_SUBSETS,
                api_scores: pd.DataFrame | None = None):
    """Table of the largest model per family (rows, largest at the top) by subset (columns), and the
    number of languages per language subset. The first column is SIZE_COL. subsets: the column
    groups, any of SUBSETS. api_scores: results of API models (see API_MODELS and load_api_scores),
    at the top of the table with the size given in API_MODELS; one row per model and mode
    (META_MODES, from the column name_language). The other models have the mode DIRECT_MODE.
    The index holds the model names, which repeat for an API model with several modes. With significance, a last BEST_COL column is added, and a third table
    is returned with per model the languages where it is significantly the best."""
    largest = largest_per_family(list(scores.model.unique()))
    columns = ["model", "lang", "deprel", "doc_id", "correct"]
    scores = scores.loc[scores.model.isin(largest.index), columns]
    # rows are identified by a key: the model, plus the mode for API models
    keys = {m: {"label": r.label, SIZE_COL: r.params_b, MODE_COL: DIRECT_MODE} for m, r in largest.iterrows()}
    api_keys = []
    if api_scores is not None:
        unknown = set(api_scores.model) - set(API_MODELS)
        assert not unknown, f"No table name for {unknown}; add them to API_MODELS"
        api_scores = api_scores.copy()
        api_scores["mode"] = api_scores.name_language.map(META_MODES)
        api_scores["key"] = api_scores.model + " " + api_scores["mode"]
        for model in API_MODELS:
            for mode in META_MODES.values():  # with the language first
                key = f"{model} {mode}"
                if key in set(api_scores.key):
                    keys[key] = {"label": API_MODELS[model][0], SIZE_COL: API_MODELS[model][1], MODE_COL: mode}
                    api_keys.append(key)
        scores = pd.concat([api_scores.drop(columns="model").rename(columns={"key": "model"})[columns], scores],
                           ignore_index=True)

    lang_groups = language_groups(sorted(scores.lang.unique()))
    table = subset_accuracy(scores, lang_groups)[[c for _, cs in table_groups(subsets) for c in cs]]
    if significance:
        # among the open models only: API models are a reference, and their modes would compete with each other
        best_langs = significant_best(scores[scores.model.isin(largest.index)])
        table[BEST_COL] = pd.Series({model: len(langs) for model, langs in best_langs.items()})  # NaN for API models
    # API models first, then the other models by size and accuracy
    others = table.loc[largest.index].assign(size=largest.params_b).sort_values(["size", "All"], ascending=False).index
    order = api_keys + list(others)
    table = table.loc[order]
    table.insert(0, MODE_COL, [keys[k][MODE_COL] for k in order])
    table.insert(0, SIZE_COL, pd.Series([keys[k][SIZE_COL] for k in order], index=order, dtype=object))
    table.index = pd.Index([keys[k]["label"] for k in order], name="model")
    n_langs = {name: len(group) for name, group in lang_groups.items()}
    if not significance:
        return table, n_langs
    names = language_names(sorted(scores.lang.unique()))
    best_table = pd.DataFrame({
        BEST_COL: table[BEST_COL].values[len(api_keys):].astype(int),
        "languages": [", ".join(sorted(names[lang] for lang in best_langs[k])) for k in others],
    }, index=table.index[len(api_keys):])
    return table, n_langs, best_table


def format_size(size) -> str:
    """"70B" for a number of parameters in billions, a string (API models) as it is."""
    if isinstance(size, str):
        return size
    return "" if pd.isna(size) else f"{size:g}B"


def cell_colors(values: np.ndarray, clim: tuple[float, float] = CLIM, cmap: str = CMAP,
                log: bool = False) -> np.ndarray:
    """RGB color per cell (cmap over clim, on a log(1 + x) scale if log, lightened with LIGHTEN)."""
    import matplotlib

    lo, hi = clim
    if log:
        values, lo, hi = np.log1p(values), np.log1p(lo), np.log1p(hi)
    rgb = matplotlib.colormaps[cmap](np.clip((values - lo) / (hi - lo), 0, 1))[..., :3]
    return LIGHTEN + (1 - LIGHTEN) * rgb


def to_latex(table: pd.DataFrame, n_langs: dict[str, int]) -> str:
    """table*, with each cell colored by its accuracy and the best model per column in bold, separately
    among the API models and among the open models (API models get no BEST_COL count), and a last row with the
    average per column over the open models.
    The column groups are those in table (see build_table), after the Size and Mode columns. API
    models (the rows not in DIRECT_MODE) are separated from the other models by a gray rule.
    A BEST_COL column is colored on its own scale (BEST_CMAP, log-scaled from 0 to its highest count)."""
    groups = [(name, cs) for name, cs in TABLE_GROUPS if all(c in table for c in cs)]
    cols = [c for _, cs in groups for c in cs]
    colors = cell_colors(table[cols].values)
    if BEST_COL in table:
        colors = np.concatenate([colors, cell_colors(table[[BEST_COL]].values, (0, table[BEST_COL].max()), BEST_CMAP, log=True)], axis=1)
        cols, groups = cols + [BEST_COL], groups + [("", [BEST_COL])]

    def cell(c, v, best, rgb):
        if pd.isna(v):  # BEST_COL of an API model
            return "--"
        text = f"{int(v)}" if c == BEST_COL else f"{100 * v:.1f}"
        if best is not None and round(100 * v, 1) == round(100 * best, 1):  # ties included
            text = f"\\textbf{{{text}}}"
        return f"\\cellcolor[HTML]{{{''.join(f'{round(255 * x):02X}' for x in rgb)}}}{text}"

    spec = "lrl" + "r" * len(cols)
    header1, rules, start = ["", "", ""], [], 4
    for name, cs in groups:
        header1.append(f"\\multicolumn{{{len(cs)}}}{{c}}{{{name}}}" if name else "")
        if name:
            rules.append(f"\\cmidrule(lr){{{start}-{start + len(cs) - 1}}}")
        start += len(cs)
    # columns without a number of languages (the deprel groups) have their name in the bottom row, as has Model
    header2 = ["", "", ""] + [c if c in n_langs else "" for c in cols]
    header3 = ["Model", SIZE_COL, MODE_COL] + [f"({n_langs[c]})" if c in n_langs else c.replace("#", "\\#") for c in cols]
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\resizebox{\textwidth}{!}{%", f"\\begin{{tabular}}{{{spec}}}",
             " & ".join(header1) + r" \\", " ".join(rules), " & ".join(header2) + r" \\",
             " & ".join(header3) + r" \\", r"\midrule"]
    n_api = int((table[MODE_COL] != DIRECT_MODE).sum())
    best_api, best_open = table[cols].iloc[:n_api].max(), table[cols].iloc[n_api:].max()  # bold per block
    for i, (model, row) in enumerate(table[cols].iterrows()):
        cells = [cell(c, v, (best_open if i >= n_api else best_api)[c], colors[i, j]) for j, (c, v) in enumerate(row.items())]
        lines.append(f"{model} & {format_size(table[SIZE_COL].iloc[i])} & {table[MODE_COL].iloc[i]} & "
                     + " & ".join(cells) + r" \\")
        if i == n_api - 1:
            lines.append(GRAY_RULE)
    # average over the models that aren't API models per column, on the same color scale; no average of BEST_COL
    acc_cols = [c for c in cols if c != BEST_COL]
    means = table[acc_cols].iloc[n_api:].mean()
    mean_colors = cell_colors(means.values[None, :])[0]
    avg_cells = [f"\\cellcolor[HTML]{{{''.join(f'{round(255 * x):02X}' for x in rgb)}}}{100 * v:.1f}" for v, rgb in zip(means, mean_colors)]
    avg_cells += [""] * (len(cols) - len(acc_cols))
    lines += [r"\midrule", "Average & & & " + " & ".join(avg_cells) + r" \\"]
    lines += [r"\end{tabular}%", "}", r"\caption{}", r"\label{tab:subset-accuracy}", r"\end{table*}"]
    return "\n".join(lines)


def best_to_latex(best_table: pd.DataFrame) -> str:
    """table* of the languages where each open model is significantly the best (the third output of build_table)."""
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\begin{tabular}{lrp{0.75\textwidth}}", r"\toprule",
             f"Model & \\{BEST_COL} & Languages \\\\", r"\midrule"]
    for model, row in best_table.iterrows():
        lines.append(f"{model} & {row[BEST_COL]} & {row.languages or '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{}", r"\label{tab:significant-best}", r"\end{table*}"]
    return "\n".join(lines)


def regions_to_latex(langs: list[str], label: str = "tab:regions") -> str:
    """table* of the languages in each region column of the accuracy table (living languages only).

    langs are the language codes of the scores (scores.lang.unique()).
    """
    lang_groups = language_groups(sorted(langs))
    names = language_names(sorted(langs))
    regions = dict(TABLE_GROUPS)["Region"]

    def tex(s: str) -> str:
        return re.sub(r"([&%#_$])", r"\\\1", s)

    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\begin{tabular}{lrp{0.8\textwidth}}",
             r"\textbf{Region} & \textbf{\#Langs} & \textbf{Languages} \\", r"\midrule"]
    for i, region in enumerate(regions):
        lang_names = sorted(names[lang] for lang in lang_groups[region])
        lines.append(rf"{region} & {len(lang_names)} & {tex(', '.join(lang_names))} \\")
        if i < len(regions) - 1:
            lines.append(GRAY_RULE)
    lines += [r"\end{tabular}", r"\caption{}", rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines)


LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_land.geojson"
# Glottolog entry whose coordinates stand in for a language without its own: macrolanguages (by a
# representative member), a dialect, and a historical stage
COORD_PROXIES = {"aze": "azj", "est": "ekk", "fas": "pes", "srd": "src", "swa": "swh", "yid": "ydd", "zho": "cmn",
                 "qpm": "poma1238", "Middle Georgian": "oge"}
# region columns of the table; hues chosen so that regions that border on the map differ most
# (scripts/validate_palette.js of the dataviz skill). Languages in no region: gray.
# EU in the blue of the EU flag, the rest of Europe in a light blue.
REGION_COLORS = {"Americas": "#eda100", "Africa": "#eb6834", "W+C Asia": "#b8338a", "S Asia": "#008300",
                 "E+SE Asia": "#1baf7a", "non-EU": "#4aa3ee", "EU": "#003399"}
NO_REGION_COLOR = "#9a9a94"
WORLD_EXTENT = (-172, 150, -42, 75)  # lon_min, lon_max, lat_min, lat_max; west edge: Central Siberian Yupik (-170)
EUROPE_EXTENT = (-11, 62, 26, 72)  # with all of W Asia (Standard Arabic at 28N)


@cache
def load_land() -> list[np.ndarray]:
    """Outer rings of the Natural Earth 1:110m land polygons, as (lon, lat) arrays."""
    import json
    from urllib.request import urlopen

    with urlopen(LAND_URL) as f:
        features = json.load(f)["features"]
    rings = []
    for feature in features:
        geom = feature["geometry"]
        polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        rings += [np.array(polygon[0]) for polygon in polygons]
    return rings


def language_coordinates(langs: list[str]) -> pd.DataFrame:
    """Glottolog latitude and longitude per language (by ISO 639-3 code or Glottocode, with COORD_PROXIES)."""
    by_iso_lat, by_glottocode_lat = glottolog_field("Latitude")
    by_iso_lon, by_glottocode_lon = glottolog_field("Longitude")
    rows = {}
    for lang in langs:
        code = COORD_PROXIES.get(lang, lang)
        lat, lon = by_iso_lat.get(code, by_glottocode_lat.get(code, "")), by_iso_lon.get(code, by_glottocode_lon.get(code, ""))
        rows[lang] = (float(lat), float(lon)) if lat and lon else (np.nan, np.nan)
    coords = pd.DataFrame.from_dict(rows, orient="index", columns=["lat", "lon"])
    missing = list(coords.index[coords.lat.isna()])
    assert not missing, f"No Glottolog coordinates for {missing}; add them to COORD_PROXIES"
    return coords


def _place_labels(ax, points: pd.DataFrame, fontsize: float, offset: float = 1.2, obstacles=None,
                  n_passes: int = 20, label_weight: float = 30, ring_cost: float = 0.4, pad: float = 0.3) -> None:
    """Label every point with its code at one of 24 positions around its dot (8 directions, at 3 distances).

    The positions are optimized jointly: starting from a greedy placement (densest clusters first), each
    label in turn moves to its cheapest position given the others, for up to n_passes passes. The cost of a position is the
    overlap with other labels (within pad points; weighted label_weight times), the overlap with other dots,
    and a penalty per step further out (ring_cost times the label's area). obstacles: (lon, lat) of other dots that labels must avoid too (e.g. unlabeled ones in a zoom box).
    A light line joins each label to its dot when it isn't right next to it.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    dots = ax.transData.transform(points[["lon", "lat"]].values)
    r = 1.6 * pt  # dot radius in pixels, roughly
    extra = ax.transData.transform(np.asarray(obstacles)) if obstacles is not None and len(obstacles) else np.empty((0, 2))
    dot_boxes = np.c_[np.r_[dots, extra] - r, np.r_[dots, extra] + r]
    # direction, and horizontal/vertical alignment of the text at that side of the dot
    directions = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
                  (1, 1, "left", "bottom"), (-1, 1, "right", "bottom"), (1, -1, "left", "top"), (-1, -1, "right", "top")]
    rings = (1, 3.5, 6)
    candidates = [(k, ring * dx, ring * dy, ha, va) for k, ring in enumerate(rings) for dx, dy, ha, va in directions]

    # text size in pixels, measured once per label
    sizes = []
    for code in points.code:
        t = ax.text(0, 0, code, fontsize=fontsize, family="monospace")
        b = t.get_window_extent(renderer)
        sizes.append((b.width, b.height))
        t.remove()

    def box_at(i, dx, dy, ha, va):
        w, h = sizes[i]
        x, y = dots[i] + np.array([dx, dy]) * offset * pt
        x0 = {"left": x, "right": x - w, "center": x - w / 2}[ha]
        y0 = {"bottom": y, "top": y - h, "center": y - h / 2}[va]
        return np.array([x0, y0, x0 + w, y0 + h])

    def padded(box):  # labels closer than pad points count as overlapping
        return box + np.array([-1, -1, 1, 1]) * pad * pt

    boxes = np.array([[box_at(i, *c[1:]) for c in candidates] for i in range(len(points))])  # (n, 24, 4)

    def overlap(box, others):
        w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
        h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
        return float((w * h).sum())

    def costs(i, current):
        others = np.delete(dot_boxes, i, axis=0)
        area = sizes[i][0] * sizes[i][1]
        return [label_weight * overlap(padded(b), current) + overlap(b, others) + ring_cost * area * c[0]
                for b, c in zip(boxes[i], candidates)]

    # greedy start, labels of dense clusters first, as they have the fewest free positions
    choice = np.zeros(len(points), dtype=int)
    order = np.argsort([-(np.linalg.norm(dots - d, axis=1) < 30 * pt).sum() for d in dots], kind="stable")
    placed = np.empty((0, 4))
    for i in order:
        choice[i] = int(np.argmin(costs(i, placed)))
        placed = np.r_[placed, boxes[i, choice[i]][None]]
    # then improve: each label moves to its cheapest position given all others
    for _ in range(n_passes):
        changed = False
        for i in order:
            best = int(np.argmin(costs(i, np.delete(boxes[np.arange(len(points)), choice], i, axis=0))))
            changed |= best != choice[i]
            choice[i] = best
        if not changed:
            break

    for i, (row, c) in enumerate(zip(points.itertuples(), choice)):
        _, dx, dy, ha, va = candidates[c]
        ax.annotate(row.code, (row.lon, row.lat), xytext=(dx * offset, dy * offset), textcoords="offset points",
                    ha=ha, va=va, fontsize=fontsize, color=row.text_color, family="monospace")
        # leader line from the edge of the dot to the nearest point of the label's box
        box, dot = boxes[i, c], dots[i]
        end = np.clip(dot, box[:2], box[2:])
        gap = np.linalg.norm(end - dot)
        if gap > r + 0.5 * pt:
            start = dot + (end - dot) * r / gap
            (x0, y0), (x1, y1) = ax.transData.inverted().transform([start, end])
            ax.plot([x0, x1], [y0, y1], color="#b5b4ad", linewidth=0.3, zorder=1.5, solid_capstyle="butt")


def plot_language_map(langs: list[str], path: str | None = None, extent=WORLD_EXTENT, figsize=(7.0, 3.3),
                      fontsize: float = 4.0, ax=None, legend: bool = True, zoom_box=None):
    """Languages at their Glottolog coordinates, labeled with their code and colored by their region column
    of the accuracy table (gray if in none); extinct languages as open circles with the color of their region. extent=EUROPE_EXTENT zooms in on Europe.
    Languages inside zoom_box (an extent, shown in another panel) get a dot and no label, and the box is drawn.

    Glottolog gives one point per language, which is a simplification for widely spoken languages.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    coords = language_coordinates(langs)
    groups = language_groups(list(langs))
    extinct = set(groups["Extinct"])
    # regions with extinct languages included, for the border color of the extinct languages
    lang2region = {lang: region for region, members in regions(list(langs)).items() for lang in members}
    points = coords.assign(region=[lang2region.get(lang, "") for lang in coords.index],
                           code=[lang if len(lang) == 3 else lang.split()[0][:4].lower() for lang in coords.index])
    points["color"] = points.region.map(REGION_COLORS).fillna(NO_REGION_COLOR)
    # text a shade darker than the dot, as the lighter hues are hard to read as text on white
    points["text_color"] = [tuple(0.72 * np.array(to_rgb(c))) for c in points.color]
    lon0, lon1, lat0, lat1 = extent
    points = points[points.lon.between(lon0, lon1) & points.lat.between(lat0, lat1)]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    for ring in load_land():
        ax.add_patch(Polygon(ring, closed=True, facecolor="#ecebe6", edgecolor="#d4d3cc", linewidth=0.3, zorder=0))
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)) if extent != WORLD_EXTENT else "equal")
    ax.set_axis_off()

    living = ~points.index.isin(extinct)
    ax.scatter(points.lon[living], points.lat[living], s=4, c=points.color[living], linewidths=0, zorder=2)
    ax.scatter(points.lon[~living], points.lat[~living], s=4, facecolors="white", edgecolors=points.color[~living],
               linewidths=0.6, zorder=2)
    ax.figure.canvas.draw()  # label sizes need a renderer with the final axes limits
    labeled = points
    if zoom_box is not None:
        zlon0, zlon1, zlat0, zlat1 = zoom_box
        labeled = points[~(points.lon.between(zlon0, zlon1) & points.lat.between(zlat0, zlat1))]
        ax.add_patch(plt.Rectangle((zlon0, zlat0), zlon1 - zlon0, zlat1 - zlat0, fill=False, edgecolor="#888",
                                   linewidth=0.5, linestyle=(0, (3, 2)), zorder=1))
    _place_labels(ax, labeled, fontsize, obstacles=points.loc[~points.index.isin(labeled.index), ["lon", "lat"]].values)

    if legend:
        # counts over all languages, as in the table header, not only those inside extent
        dot = dict(marker="o", linestyle="", markersize=3, markeredgewidth=0)
        handles = [Line2D([], [], markerfacecolor=c, label=f"{region} ({len(groups[region])})", **dot)
                   for region, c in REGION_COLORS.items()]
        n_other = len(set(langs) - extinct - set(lang2region))
        handles.append(Line2D([], [], markerfacecolor=NO_REGION_COLOR, label=f"Other regions ({n_other})", **dot))
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=3, markerfacecolor="white",
                              markeredgecolor="#555", markeredgewidth=0.6, label=f"Extinct ({len(extinct)})"))
        ax.legend(handles=handles, loc="lower left", fontsize=fontsize + 0.5, frameon=False, handletextpad=0.2,
                  borderaxespad=0.2)
    if path:
        ax.figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return ax


def plot_language_maps(langs: list[str], path: str | None = None, width: float = 7.0, fontsize: float = 4.0):
    """The world map (Europe unlabeled, in a dashed box) next to a zoomed-in map of Europe, for a figure*."""
    import matplotlib.pyplot as plt

    def ratio(extent):
        lon0, lon1, lat0, lat1 = extent
        scale = np.cos(np.radians((lat0 + lat1) / 2)) if extent != WORLD_EXTENT else 1
        return (lon1 - lon0) * scale / (lat1 - lat0)

    ratios = [ratio(WORLD_EXTENT), ratio(EUROPE_EXTENT)]
    fig, (world, europe) = plt.subplots(1, 2, figsize=(width, width / sum(ratios)), width_ratios=ratios,
                                        gridspec_kw=dict(wspace=0.02))
    plot_language_map(langs, extent=WORLD_EXTENT, ax=world, fontsize=fontsize, zoom_box=EUROPE_EXTENT)
    plot_language_map(langs, extent=EUROPE_EXTENT, ax=europe, fontsize=fontsize, legend=False)
    if path:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return fig


def plot_heatmap(table: pd.DataFrame, n_langs: dict[str, int], path: str) -> None:
    """The same table as a heatmap of 3.25in wide (one ACL column)."""
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 6.5, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(3.25, 0.2 * len(table) + 0.75), layout="constrained")
        sizes, modes = table[SIZE_COL], table[MODE_COL]
        table = table.drop(columns=[BEST_COL, SIZE_COL, MODE_COL], errors="ignore")
        groups = [cs for _, cs in TABLE_GROUPS if all(c in table for c in cs)]
        ax.imshow(cell_colors(table.values), aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{100 * table.values[i, j]:.1f}", ha="center", va="center", fontsize=5.5)
        labels = [f"{c} ({n_langs[c]})" if c in n_langs else c for c in table.columns]
        ax.set_xticks(range(table.shape[1]), labels, fontsize=6, rotation=45, ha="left", rotation_mode="anchor")
        ax.set_yticks(range(table.shape[0]), [f"{m} {format_size(s)}".strip() + ("" if d == DIRECT_MODE else f" ({d.replace(r'$\mu$', 'μ')})")
                                           for m, s, d in zip(table.index, sizes, modes)])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        # white gaps between the column groups
        edges = np.cumsum([len(cs) for cs in groups])[:-1] - 0.5
        for x in edges:
            ax.axvline(x, color="white", linewidth=2.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores_dir", default="word_order_v2.19_scores")
    parser.add_argument("--latex_out", default=None, help="File to write the LaTeX table to; printed if not given")
    parser.add_argument("--heatmap_out", default=None, help="Optional PDF of the same table as a heatmap")
    parser.add_argument("--significance", action="store_true",
                        help=f"Add a {BEST_COL} column: languages where the model is significantly the best")
    parser.add_argument("--subsets", nargs="+", choices=list(SUBSETS), default=list(DEFAULT_SUBSETS),
                        help="Column groups of the table (All is always shown)")
    parser.add_argument("--api_dir", default=None,
                        help=f"Folder with the results of API models (default: {{scores_dir}}/{API_DIR}, if it exists)")
    args = parser.parse_args()

    models = [p.stem.replace("__", "/") for p in sorted(Path(args.scores_dir).glob("*.parquet"))]
    largest = largest_per_family(models)
    print(largest[["family", "params_b", "instruct"]].to_string(), file=sys.stderr)

    api_dir = Path(args.api_dir or Path(args.scores_dir) / API_DIR)
    api_scores = load_api_scores(api_dir) if api_dir.is_dir() else None
    table, n_langs, *best_table = build_table(load_scores(args.scores_dir, list(largest.index)), args.significance,
                                              args.subsets, api_scores)
    if best_table:
        print(best_to_latex(best_table[0]), file=sys.stderr)
    latex = to_latex(table, n_langs)
    if args.latex_out:
        with open(args.latex_out, "w") as f:
            f.write(latex + "\n")
    else:
        print(latex)
    if args.heatmap_out:
        plot_heatmap(table, n_langs, args.heatmap_out)


if __name__ == "__main__":
    main()
