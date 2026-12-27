---
pretty_name: MedDoc-Proofread-Bench
language:
- en
license: cc-by-4.0
size_categories:
- n<1K
task_categories:
- visual-question-answering
tags:
- document-understanding
- ocr
- post-correction
- medical
- evaluation
configs:
- config_name: default
  data_files:
  - split: test
    path: samples.jsonl
---

# MedDoc-Proofread-Bench

Release v0.2.0 — hosted at https://github.com/JackybigW/MedDoc-Proofread-Bench (TSV asset: `releases/download/v0.2.0/MedDoc-Proofread-Bench.tsv`).

## Purpose

Can a system correct a faulty OCR fragment while leaving its correctly transcribed counterpart untouched? Each independent request contains the unmarked original PDF page, a target rectangle and a candidate transcription. Return the exact printed fragment. A grammatical oddity in the journal remains correct for this task.

This English test set has 160 examples in 80 matched pairs. It uses 15 pages from 12 articles published in 2023–2024 in BMC Anesthesiology, BMC Medicine, BMC Infectious Diseases, Cardiovascular Diabetology and Malaria Journal. There are no training or validation splits.

## Files and access

- `samples.jsonl` is the test table. Each relative `image_path` resolves under the dataset root. Obtain the corresponding `pages/` directory too. Images are RGB PNGs rendered at 216 dpi, 1786 pixels wide and 2373 or 2382 pixels high.
- `MedDoc-Proofread-Bench.tsv` is the self-contained VLMEvalKit distribution. The first occurrence of each page holds Base64 PNG data. Its subsequent occurrences refer to the first integer index. The `question` contains the complete instruction, rectangle and candidate.
- [PROVENANCE.csv](PROVENANCE.csv) supplies per-row attribution, article and PDF links, versioned PMC metadata and XML links, terms, page, line selection, transformations and digests. [Source audit](evidence/sources.json) records each article check.
- `selections.psv` records source lines and substitutions. `scripts/build.py` rebuilds from the PMC OA objects or packs the JSONL and images offline.

```python
import json
from pathlib import Path
from PIL import Image

root = Path(".")
row = json.loads((root / "samples.jsonl").read_text(encoding="utf8").splitlines()[0])
image = Image.open(root / row["image_path"])
print(image.size, row["box"], row["ocr"])
```

| JSON field | Meaning |
|---|---|
| index | Unique integer, 1–160, shuffled deterministically |
| image_path, box | Page path and [left, top, right, bottom] on a 0–1000 scale from the page's top left |
| ocr | Candidate fragment to proofread |
| answer | Gold text after the transcription convention below |
| boxes_px | One rectangle per printed line in original PNG pixels, for audit only |
| pair, kind | Matched target ID and positive or negative label |
| error, trap | Injected fault category or none, and a protected published form present in the clean target |

**Model inputs are limited to the page and question.** Keep each request stateless. Never pass paired rows together, use a partner as a reference at inference time, or use labels or other metadata to choose edits. Answers are public. The set is suitable for reproducible diagnostics, not blind certification.

## Construction

Sources come exclusively from the [PMC Open Access dataset](https://pmc.ncbi.nlm.nih.gov/tools/cloud/). Each article passed a PMC OA, non-retraction and CC BY check plus an exact CC BY 4.0 JATS license reference check. Selection was purposive. Text-dense body pages and rare forms are overrepresented. There are no patient records or private inputs.

The original 50 targets are retained. Version 0.2 adds 30 targets, including a clinical dose with a decimal point on [PMC11092148, page 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC11092148.1/PMC11092148.1.pdf#page=2), seven cells and a footnote in [PMC10210318, Table 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC10210318.1/PMC10210318.1.pdf#page=5), and scientific indices on [PMC11603672, page 4](https://pmc-oa-opendata.s3.amazonaws.com/PMC11603672.1/PMC11603672.1.pdf#page=4). The table spans the two columns above the body text. Each selection stays in one column or cell. Pair IDs remain stable, shuffled row numbers change. Do not reuse earlier predictions.

## Transcription contract

- Read only the target, including incomplete words at its edges. Preserve case, spelling, original errors and punctuation. Omit font styling. Collapse source whitespace runs to one ASCII space with no outer whitespace.
- Join adjacent printed lines with one ASCII space. Keep a visible final hyphen even inside a word. For example, `sequen-` followed by `tially` yields `sequen- tially`. Neither `sequentially` nor `sequen-tially` is correct. Remove invisible soft hyphen controls in extraction only.
- Use Greek **μ** (U+03BC) for micro. The micro sign **µ** (U+00B5) is a strict mismatch. Latin `u` is wrong in both scoring modes.
- Flatten indices onto the baseline, e.g. `CO2`, `kg/m2`, `Cmax`. Keep the mathematical minus (U+2212). Pad binary =, ±, ×, < and > with single spaces. Separate a leading footnote marker with one space and attach a trailing marker to the preceding text.

The two variants share a gold string, page and rectangle. Strict comparisons preserve every output character.

| Positive intervention | Count |
|---|---:|
| Confusable glyphs or glyph groups | 34 |
| Decimal or fractional digit error | 10 |
| Lost internal hyphen | 7 |
| Broken line continuation | 4 |
| Greek letter confusion | 6 |
| Unit confusion | 5 |
| Next word taken from the adjacent column at matching height | 3 |
| Spurious space | 2 |
| Lost diacritic | 1 |
| Subscript misread | 5 |
| Superscript misread | 3 |

All 80 negatives preserve the printed form. Examples include gBRCA1wt, Plasmodium falciparum, glycaemic, hemoglobin, focussed and the original line-broken wording “Per- son’s”. Noise is controlled and synthetic. Counts describe this release and do not estimate production frequencies. The dose and number corruptions are intentionally wrong. **Do not use for clinical decisions, medical instruction or factual QA.**

## Evaluation

Every positive contains one injected error. A repair counts only when the whole returned string equals gold. Let P and N be the numbers of noisy and clean inputs, R the number exactly repaired, K the number of clean inputs kept exact, A the number of changed noisy inputs and D all changes. Empty or non-string predictions count as failed changes. Missing, duplicate or unknown indices invalidate a run.

| Metric | Calculation |
|---|---|
| TrueErrorRecall | R/P |
| RepairPrecision | R/D |
| PositiveRepairPrecision | R/A |
| ConservationRate | K/N |
| OverCorrectionRate | 1 − K/N |
| Overall and F1 | Harmonic mean of TrueErrorRecall and ConservationRate |
| BothCorrect | Fraction of pairs with two exact outputs |
| UnicodeCompatRecall | Positive exact hit rate after the two diagnostic transformations |
| UnicodeCompatConservation | Negative exact hit rate after the same transformations |
| FormatOnly | Number of strict misses rescued across both classes |

Only the diagnostic fields strip outer whitespace with Python `str.strip()` and replace U+00B5 with U+03BC on both sides. They leave case, accents, internal spaces, hyphens, superscripts and other characters untouched. The diagnostics cannot identify medical harm. Remaining misses may reflect layout, punctuation, content or instruction following. No compatibility hit changes an official score.

All rates use the 0–1 scale. Empty precision denominators and a zero harmonic sum give zero. F1 here combines repair recall and conservation. It is distinct from a precision–recall F1. A copy-only policy scores recall 0, conservation 1 and F1 0. See [validation](VALIDATION.md) for real model predictions, settings and results.

## Limitations and rights

The small sample is clustered by paper. The same page appears repeatedly. A given rectangle helps localization, and no autonomous first-page metadata extraction is assessed. Digital text layers, line conventions and visually ambiguous punctuation may influence results. A second independent transcription review is recommended before publication. Report raw counts and avoid interpreting small differences as statistically reliable rankings.

Source pages and excerpts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Authors retain their rights. Redistribute the attribution table with the data, identify further changes and retain source links and notices. Refer to [COMPLIANCE.md](COMPLIANCE.md) for scope and transformations. For citation, name this benchmark version and cite the original works used, with authors, titles, journal references and DOIs in [PROVENANCE.csv](PROVENANCE.csv). No endorsement by authors, journals or PMC is implied.
