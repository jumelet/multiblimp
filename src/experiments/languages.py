"""English names of languages, from LinguaMeta and Glottolog.

Languages are identified by ISO 639-3 code, or by Glottocode for languages without one (e.g. "suan1234").
"""

from functools import cache

import pandas as pd

from experiments.speakers import get_linguameta

GLOTTOLOG_URL = "https://raw.githubusercontent.com/glottolog/glottolog-cldf/v5.4/cldf/languages.csv"
# Names that replace the LinguaMeta/Glottolog one: missing or unwieldy, or (gwi) with a character pdfLaTeX can't typeset
NAME_OVERRIDES = {
    "gwi": "Gwich'in", "qpm": "Pomak", "fro": "Old French", "grc": "Ancient Greek", "egy": "Ancient Egyptian", "xcl": "Classical Armenian",
}


@cache
def load_glottolog() -> pd.DataFrame:
    return pd.read_csv(GLOTTOLOG_URL, dtype=str, keep_default_na=False)


def glottolog_field(field: str) -> tuple[pd.Series, pd.Series]:
    """A Glottolog field by ISO 639-3 code and by Glottocode."""
    glottolog = load_glottolog()
    by_iso = glottolog[glottolog.ISO639P3code != ""].drop_duplicates("ISO639P3code").set_index("ISO639P3code")[field]
    return by_iso, glottolog.set_index("ID")[field]


def language_names(langs: list[str]) -> dict[str, str]:
    """English name per language: from NAME_OVERRIDES, else LinguaMeta, else Glottolog, else the code itself."""
    linguameta = get_linguameta(langs)
    by_iso, by_glottocode = glottolog_field("Name")
    return {lang: NAME_OVERRIDES[lang] if lang in NAME_OVERRIDES else linguameta[lang]["english_name"] if lang in linguameta
            else by_iso.get(lang, by_glottocode.get(lang, lang)) for lang in langs}
