from __future__ import annotations

import html
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Iterable

import nltk
import pymorphy3
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from razdel import tokenize

_CLEAN_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b|[^a-zа-яё\s-]", re.I)
_SPACE_RE = re.compile(r"\s+")
_CYR_RE = re.compile(r"[а-яё]", re.I)
_MORPH = pymorphy3.MorphAnalyzer()


def _get_stopwords() -> set[str]:
    try:
        return set(stopwords.words("russian")) | set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("russian")) | set(stopwords.words("english"))


_STOPWORDS = _get_stopwords()


@lru_cache(maxsize=50_000)
def _lemmatize(word: str) -> str:
    return _MORPH.parse(word)[0].normal_form if _CYR_RE.search(word) else word


def preprocess_text(raw_html: str) -> tuple[str, str]:
    if not raw_html:
        return "", ""
    plain = _SPACE_RE.sub(" ", html.unescape(BeautifulSoup(raw_html, "html.parser").get_text(" "))).strip()
    cleaned = _SPACE_RE.sub(" ", _CLEAN_RE.sub(" ", plain.lower().replace("ё", "е"))).strip()
    lemmas = [
        lemma
        for tok in tokenize(cleaned)
        if len(w := tok.text.strip("-")) >= 2
        and w not in _STOPWORDS
        and len(lemma := _lemmatize(w)) >= 2
        and lemma not in _STOPWORDS
    ]
    return plain, " ".join(lemmas)


def preprocess_descriptions(raw_descriptions: Iterable[str], max_workers: int = 8) -> tuple[list[str], list[str]]:
    items = list(raw_descriptions)
    if not items:
        return [], []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        res = list(pool.map(preprocess_text, items))
    return [r[0] for r in res], [r[1] for r in res]
