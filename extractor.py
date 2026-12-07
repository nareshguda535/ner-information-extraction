"""Named-entity extraction with three engines, best available wins:

  1. spaCy (en_core_web_sm) when installed with its model
  2. Hugging Face token classification (dslim/bert-base-NER) when
     ENABLE_HF_NER=1 and transformers is installed
  3. A fully implemented rule/regex fallback (dates, money, organisation
     suffix patterns, capitalised-name patterns) — no dependencies

Labels are normalised to PERSON / ORG / DATE / MONEY.
"""
from __future__ import annotations

import os
import re

MONTHS = ("January|February|March|April|May|June|July|August|September|"
          "October|November|December")
DATE_RE = re.compile(rf"\b(?:{MONTHS}) \d{{1,2}}, \d{{4}}\b")
MONEY_RE = re.compile(r"\$[\d,]+(?:\.\d{2})?\b")
ORG_SUFFIX = (
    r"(?:Corporation|Inc\.|Corp\.|LLC|Ltd\.|Technologies|Systems|Labs|"
    r"Group|Bank|University|Airlines|Solutions|Health)"
)
# Up to two capitalised name words, then a recognisable organisation suffix
# (which may itself be the legal form, e.g. "Acme Technologies Inc.").
ORG_RE = re.compile(r"\b(?:[A-Z][a-z]+ ){0,2}" + ORG_SUFFIX + r"(?![a-z])")
PERSON_RE = re.compile(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b")
NOT_PEOPLE = {"Service Agreement", "New York"}


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars)


def regex_extract(text: str) -> list[dict]:
    found: list[tuple[int, dict]] = []
    spans: list[tuple[int, int]] = []

    for label, pattern in (("MONEY", MONEY_RE), ("DATE", DATE_RE), ("ORG", ORG_RE)):
        for m in pattern.finditer(text):
            # Skip matches that sit inside an already-claimed span.
            if any(m.start() >= s and m.end() <= e for s, e in spans):
                continue
            found.append((m.start(), {"text": m.group(), "label": label}))
            spans.append((m.start(), m.end()))

    masked = _mask(text, spans)
    for m in PERSON_RE.finditer(masked):
        name = m.group(1)
        if name in NOT_PEOPLE:
            continue
        found.append((m.start(), {"text": name, "label": "PERSON"}))

    return [ent for _, ent in sorted(found, key=lambda pair: pair[0])]


def spacy_extract(text: str, nlp) -> list[dict]:
    label_map = {"PERSON": "PERSON", "ORG": "ORG", "DATE": "DATE", "MONEY": "MONEY"}
    doc = nlp(text)
    return [
        {"text": ent.text, "label": label_map[ent.label_]}
        for ent in doc.ents
        if ent.label_ in label_map
    ]


def hf_extract(text: str) -> list[dict]:
    from transformers import pipeline

    ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    label_map = {"PER": "PERSON", "ORG": "ORG", "MISC": "ORG"}
    out = []
    for ent in ner(text):
        label = label_map.get(ent["entity_group"])
        if label:
            out.append({"text": ent["word"], "label": label})
    return out


def get_extractor():
    """Return (engine_name, extract_fn). Never raises."""
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
        return "spaCy en_core_web_sm", lambda text: spacy_extract(text, nlp)
    except Exception:
        pass
    if os.environ.get("ENABLE_HF_NER") == "1":
        try:
            # Probe once so a download failure falls back cleanly.
            hf_extract("Test")
            return "Hugging Face dslim/bert-base-NER", hf_extract
        except Exception:
            pass
    return "rule/regex fallback", regex_extract
