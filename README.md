# NER Information Extraction — spaCy / Hugging Face / Rules

Named-entity extraction over sample business documents (a contract, a news
item, an invoice note), extracting **PERSON, ORG, DATE and MONEY** entities
and scoring them against hand-labelled gold data.

## Engines (best available wins, always reported)

1. **spaCy** `en_core_web_sm` when installed with its model
2. **Hugging Face** token classification (`dslim/bert-base-NER`) when
   `ENABLE_HF_NER=1` and transformers is available
3. **Rule/regex fallback** — fully implemented, zero dependencies: date and
   money patterns, organisation-suffix patterns ("… Technologies",
   "… Corporation", "… LLC"), and capitalised-name patterns applied after
   masking the stronger entity types so spans never double-count

## What it demonstrates

- The full NER workflow: documents → extraction → evaluation
- Honest entity-level scoring: exact text+label matches counted with
  multiplicity, reported as precision / recall / F1 against `gold.json`
- Engine abstraction with graceful degradation — the fallback is a real
  extractor, not a stub, and the demo names the engine that ran

## Tech stack

Python · spaCy · Hugging Face Transformers · regex/rule-based NLP

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional; fallback works without
```

## Run the demo

```bash
python demo.py
```

Prints the entities found in each document, per-document TP/FP/FN, and the
overall entity-level precision, recall and F1.

## Project structure

```
extractor.py    engine selection (spaCy -> HF -> regex) + all extractors
sample_docs/    the three sample documents
gold.json       hand-labelled entities per document (with multiplicity)
demo.py         extraction + entity-level P/R/F1 evaluation
```

## Skills demonstrated

NLP / named-entity recognition · spaCy · transformer token classification ·
rule-based extraction · evaluation against gold labels (precision/recall/F1)
