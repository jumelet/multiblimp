"""
Linear (mixed-effects) modelling of LM performance via pymer4 (lm / lmer in R).

Example
-------
>>> import sys; sys.path.append("../src")       # from notebooks/
>>> from experiments.lmer import fit_model
>>> model = fit_model(
...     df,
...     predictors=["log_n_params", "model_family", "word_order_entropy"],
...     response="accuracy",
...     random_effects=["lang"],                 # -> (1|lang)
... )
>>> model.summary()                              # pretty table
>>> model.summary(pretty=False)                  # raw R summary
>>> model.result_fit                             # fixed effects as a DataFrame
>>> model.ranef_var                              # random-effect variances (lmer only)
>>> model.variable_types                         # inferred types per column
"""

import re
from typing import Iterable, Literal

import pandas as pd
import polars as pl

VarType = Literal["continuous", "categorical"]

_IDENTIFIER = re.compile(r"[A-Za-z_.][A-Za-z0-9_.]*")
_R_FUNCS = {"I", "log", "exp", "sqrt", "poly", "scale", "offset", "abs"}


def fit_model(
    df: pd.DataFrame | pl.DataFrame,
    predictors: list[str],
    response: str,
    normalize: bool = True,
    normalize_response: bool = False,
    random_effects: str | Iterable[str] | None = None,
    categorical: Iterable[str] | None = None,
    continuous: Iterable[str] | None = None,
    **fit_kwargs,
):
    """Fit a linear model (``lm``) or, if random effects are given, a linear
    mixed-effects model (``lmer``) and return the fitted pymer4 model.

    Args:
        df: dataframe holding the response, predictors and grouping columns.
        predictors: fixed-effect terms. Plain column names, or R terms that
            combine columns such as ``"a:b"`` or ``"a*b"``.
        response: name of the response column.
        normalize: z-score continuous predictors, so their effects are comparable.
            Statistics are computed on the rows that remain after dropping
            missing values, i.e. on the data the model is fit on.
        normalize_response: also z-score the response. Off by default, so the
            estimates are in the response's own units (e.g. accuracy).
        random_effects: grouping columns or full R random-effect terms. A bare
            column name ``"lang"`` becomes ``(1|lang)``; anything containing
            ``"|"`` (e.g. ``"(1 + x | lang)"``) is used verbatim.
        categorical / continuous: force the type of specific columns,
            overriding the inference.
        **fit_kwargs: passed on to ``model.fit()``.

    Returns:
        A fitted ``pymer4.models.lm`` or ``pymer4.models.lmer`` object, with an
        extra ``.variable_types`` dict and ``.normalization`` dict (mean/std per
        z-scored column, to map coefficients back to the original scale).
    """
    data, formula, var_types, norm_stats = prepare_data(
        df,
        predictors,
        response,
        normalize=normalize,
        normalize_response=normalize_response,
        random_effects=random_effects,
        categorical=categorical,
        continuous=continuous,
    )

    from pymer4.models import lm, lmer

    model_cls = lmer if _random_terms(random_effects) else lm
    model = model_cls(formula, data=data)

    # Grouping factors are left to lme4; only fixed-effect factors get contrasts.
    group_cols = _columns_in_terms(t.split("|")[1] for t in _random_terms(random_effects))
    factors = [
        c for c, t in var_types.items()
        if t == "categorical" and c != response and c not in group_cols
    ]
    if factors:
        model.set_factors(factors)

    model.fit(**fit_kwargs)

    model.variable_types = var_types
    model.normalization = norm_stats

    return model


def prepare_data(
    df: pd.DataFrame | pl.DataFrame,
    predictors: list[str],
    response: str,
    normalize: bool = True,
    normalize_response: bool = False,
    random_effects: str | Iterable[str] | None = None,
    categorical: Iterable[str] | None = None,
    continuous: Iterable[str] | None = None,
) -> tuple[pl.DataFrame, str, dict[str, VarType], dict[str, tuple[float, float]]]:
    """Select, clean and (optionally) normalize the data and build the formula.

    Kept separate from :func:`fit_model` so it can be inspected without R.

    Returns:
        (data, formula, variable_types, normalization_stats)
    """
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    random_terms = _random_terms(random_effects)
    fixed_cols = _columns_in_terms(predictors)
    # (slopes | groups): slope variables are treated like predictors, grouping
    # factors are always categorical.
    slope_cols = _columns_in_terms(t.split("|")[0] for t in random_terms)
    group_cols = _columns_in_terms(t.split("|")[1] for t in random_terms)
    model_cols = list(dict.fromkeys([*fixed_cols, *slope_cols]))
    columns = list(dict.fromkeys([response, *model_cols, *group_cols]))

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in dataframe: {missing}")

    data = df.select(columns)
    n_before = data.height
    data = data.drop_nulls().filter(
        pl.all_horizontal(
            [~pl.col(c).is_nan() for c in columns if data.schema[c].is_float()] or [pl.lit(True)]
        )
    )
    if data.height < n_before:
        print(f"Dropped {n_before - data.height}/{n_before} rows with missing values")

    var_types = {
        c: infer_type(data[c], categorical=categorical, continuous=continuous)
        for c in columns
    }
    for c in group_cols:
        if c in model_cols:
            raise ValueError(f"{c!r} is used both as a grouping factor and a predictor")
        var_types[c] = "categorical"

    if var_types[response] != "continuous":
        raise ValueError(
            f"Response {response!r} was inferred as categorical; lm/lmer need a "
            "continuous response (pass continuous=[response] to override)."
        )

    # R needs strings/factors for categorical columns, not numbers or bools.
    cast = [
        pl.col(c).cast(pl.String)
        for c, t in var_types.items()
        if t == "categorical" and data.schema[c] != pl.String
    ]
    if cast:
        data = data.with_columns(cast)

    norm_stats = {}
    to_scale = [c for c in model_cols if normalize and var_types[c] == "continuous"]
    if normalize_response:
        to_scale.append(response)
    if to_scale:
        exprs = []
        for c in dict.fromkeys(to_scale):
            mean, std = data[c].mean(), data[c].std()
            if not std:
                raise ValueError(f"Column {c!r} has zero variance")
            norm_stats[c] = (mean, std)
            exprs.append(((pl.col(c) - mean) / std).alias(c))
        data = data.with_columns(exprs)

    formula = f"{response} ~ " + " + ".join([*predictors, *random_terms])

    return data, formula, var_types, norm_stats


def infer_type(
    series: pl.Series,
    categorical: Iterable[str] | None = None,
    continuous: Iterable[str] | None = None,
) -> VarType:
    """Numeric columns with more than two distinct values are continuous;
    everything else (strings, categoricals, booleans, binary 0/1) is categorical."""
    if categorical and series.name in categorical:
        return "categorical"
    if continuous and series.name in continuous:
        return "continuous"
    if series.dtype == pl.Boolean or not series.dtype.is_numeric():
        return "categorical"
    if series.n_unique() <= 2:
        return "categorical"
    return "continuous"


def _random_terms(random_effects: str | Iterable[str] | None) -> list[str]:
    if random_effects is None:
        return []
    if isinstance(random_effects, str):
        random_effects = [random_effects]
    terms = []
    for r in random_effects:
        r = r.strip()
        if "|" in r:
            terms.append(r if r.startswith("(") else f"({r})")
        else:
            terms.append(f"(1|{r})")
    return terms


def _columns_in_terms(terms: Iterable[str]) -> list[str]:
    """Extract the column names used in R formula terms."""
    cols = []
    for term in terms:
        for name in _IDENTIFIER.findall(term):
            if name in _R_FUNCS or re.fullmatch(r"[0-9.]+", name):
                continue
            cols.append(name)
    return list(dict.fromkeys(cols))


def to_latex(
    model,
    labels: dict[str, str] | None = None,
    caption: str = "",
    label: str = "tab:lmer",
    decimals: int = 2,
    se: bool = False,
    ci: bool = False,
) -> str:
    """A booktabs LaTeX table of a fitted model from :func:`fit_model`.

    Fixed effects (estimate and p, optionally SE and 95% CI), random-effect standard
    deviations, the number of observations and groups, and the model formula below the table.

    Args:
        model: fitted pymer4 lm/lmer model.
        labels: display names per column, e.g. ``{"log_params": "Size",
            "entropy_delta": r"$\\Delta H$"}``; used in the table and the formula.
            Columns without a label are shown as their (escaped) name.
        caption, label: of the table float.
        decimals: for estimates, SEs and CIs; p-values get one more.
    """
    labels = labels or {}

    def name(col):
        return labels.get(col, col.replace("_", r"\_"))

    def term_name(term):
        if term == "(Intercept)":
            return "Intercept"
        return r" $\times$ ".join(name(c) for c in term.split(":"))

    def num(x):
        return f"{x:.{decimals}f}".replace("-", "$-$")

    def pval(p):
        return "$<$.001" if p < 0.001 else f"{p:.{decimals + 1}f}"

    def stars(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

    # (header, alignment, cell) per fixed-effect column
    columns = [(r"$\beta$", "r", lambda r: num(r["estimate"]))]
    if se:
        columns.append(("SE", "r", lambda r: num(r["std_error"])))
    if ci:
        columns.append((r"95\% CI", "c", lambda r: f"[{num(r['conf_low'])}, {num(r['conf_high'])}]"))
    columns.append(("$p$", "r", lambda r: pval(r["p_value"])))
    columns.append(("", "l", lambda r: stars(r["p_value"])))
    empty = " &" * (len(columns) - 1)

    rows = [r"\textit{Fixed effects} & " + " & ".join(h for h, _, _ in columns) + r" \\", r"\midrule"]
    for r in model.result_fit.iter_rows(named=True):
        rows.append(f"{term_name(r['term'])} & " + " & ".join(cell(r) for _, _, cell in columns) + r" \\")

    if getattr(model, "ranef_var", None) is not None:
        rows += [r"\midrule", rf"\textit{{Random effects}} & SD{empty} \\", r"\midrule"]
        for r in model.ranef_var.iter_rows(named=True):
            term = r["term"]
            if term.startswith("cor__"):
                continue
            term = term.removeprefix("sd__")
            if r["group"] == "Residual":
                desc = "Residual"
            else:
                group = r" $\times$ ".join(name(c) for c in r["group"].split(":"))
                desc = group if term == "(Intercept)" else f"{group}: {term_name(term)}"
            rows.append(f"{desc} & {num(r['estimate'])}{empty} \\\\")

    # N and number of groups per grouping factor
    groups = []
    for t in _random_terms(_formula_parts(model.formula)[2]):
        cols = _columns_in_terms([t.split("|")[1]])
        n = model.data.select(cols).unique().height
        groups.append(r" $\times$ ".join(name(c) for c in cols) + f": {n:,}")
    n_obs = f"{model.data.height:,}".replace(",", "{,}")
    footer = f"$N = {n_obs}$" + (f" ({', '.join(dict.fromkeys(groups))})" if groups else "")
    footer += r"; *** $p<.001$, ** $p<.01$, * $p<.05$"

    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "".join(a for _, a, _ in columns) + "}",
        r"\toprule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"{\footnotesize " + footer + r"\par",
        _formula_latex(model.formula, name) + r"\par}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ])


def _formula_parts(formula: str) -> tuple[str, list[str], list[str]]:
    """Split an R formula into (response, fixed terms, random terms) at top-level '+'."""
    response, rhs = formula.split("~", 1)
    terms, depth, current = [], 0, ""
    for ch in rhs:
        depth += (ch == "(") - (ch == ")")
        if ch == "+" and depth == 0:
            terms.append(current.strip())
            current = ""
        else:
            current += ch
    terms.append(current.strip())
    fixed = [t for t in terms if "|" not in t]
    random = [t for t in terms if "|" in t]
    return response.strip(), fixed, random


def _formula_latex(formula: str, name) -> str:
    """The formula in math mode with display names; breaks lines at the '+'s if needed."""
    def text(col):
        return rf"\text{{{name(col)}}}"

    def product(term, sep):
        return r" \times ".join("1" if c.strip() == "1" else text(c.strip()) for c in term.split(sep))

    response, fixed, random = _formula_parts(formula)
    fixed_tex = [product(t.replace(":", "*"), "*") for t in fixed]
    random_tex = []
    for t in random:
        slopes, group = t.strip("()").split("|")
        slopes_tex = " + ".join("1" if s.strip() == "1" else text(s.strip()) for s in slopes.split("+"))
        random_tex.append(rf"({slopes_tex} \mid {product(group, ':')})")
    return rf"${text(response)} \sim " + " + ".join(fixed_tex + random_tex) + "$"
