# MedDoc-Proofread-Bench (v0.2.0)

**A paired multimodal document benchmark for conservative medical OCR post-correction: high true-error recall × zero over-correction on clean printed text.**

## Overview

Existing OCR and document-VQA benchmarks primarily measure edit distance or text accuracy, missing a critical real-world failure mode of vision-language models (VLMs): **over-correction** — needlessly "fixing" valid rare medical terminology, Latin species names, gene symbols (`gBRCA1wt`), Greek letters (`NF-κB`, `β-cells`, `μg/mL`), original journal spelling variants (`glycaemic`, `focussed`), or exact numerical doses.

**MedDoc-Proofread-Bench v0.2.0** pairs **80 controlled OCR-corrupted fragments (positives)** with **80 matched clean printed counterparts (negatives)** across **15 original PDF page renders** from **12 PubMed Central Open Access (CC-BY 4.0)** medical articles (**160 independent test examples**).

- **Immutable VLMEvalKit TSV release asset**: `MedDoc-Proofread-Bench.tsv` (MD5: `51307185105ad72033948a433e94766f`), attached to GitHub Release `v0.2.0`.
- **Zero LLM judge**: Deterministic character-exact scoring (`TrueErrorRecall`, `ConservationRate`, `OverCorrectionRate`, `RepairPrecision`, `BothCorrect`, harmonic-mean `Overall`/`F1`, plus narrow diagnostic `UnicodeCompatRecall` / `UnicodeCompatConservation`).
- **Full row-level provenance**: Every example is traceable to its PMC article URL, versioned PDF/XML links, CC-BY 4.0 JATS verification, and SHA-256 digest in [`PROVENANCE.csv`](PROVENANCE.csv).

## Baseline Results (v0.2.0, 160 Examples)

| Method | True-Error Recall | Conservation (Clean) | Over-Correction | Repair Precision | Both Correct | Overall (F1) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct (full page) | 30.00% (24/80) | 57.50% (46/80) | 42.50% | 26.97% | 28.75% | 0.3943 |
| Qwen3-VL-8B-Instruct (full page) | 65.00% (52/80) | 78.75% (63/80) | 21.25% | 57.78% | 62.50% | 0.7122 |
| Qwen3-VL-2B-Instruct (page + zoom) | 67.50% (54/80) | 92.50% (74/80) | 7.50% | 78.26% | 67.50% | 0.7805 |
| Qwen3-VL-8B-Instruct (page + zoom) | **81.25% (65/80)** | 88.75% (71/80) | 11.25% | 75.58% | **81.25%** | **0.8483** |
| Tesseract English Fast (crop) | 43.75% (35/80) | 43.75% (35/80) | 56.25% | 28.23% | 43.75% | 0.4375 |
| Tesseract English Best (crop) | 41.25% (33/80) | 41.25% (33/80) | 58.75% | 26.40% | 41.25% | 0.4125 |
| Tesseract Agreement-or-Copy (crop) | 38.75% (31/80) | 75.00% (60/80) | 25.00% | 43.66% | 38.75% | 0.5110 |

## Documentation & Verification

- [`DATASET_CARD.md`](DATASET_CARD.md) — dataset schema, transcription contract, fault taxonomy, metrics, and limitations.
- [`PROVENANCE.csv`](PROVENANCE.csv) — row-level PMC OA CC-BY 4.0 attribution and SHA-256 digests.
- [`COMPLIANCE.md`](COMPLIANCE.md) — licensing and compliance statement.
- `python3 -m unittest discover -s overlay/tests -v` — run deterministic scorer unit tests.

## Licensing

- **Benchmark code & evaluation scripts**: MIT License.
- **Source PDF page renders & text excerpts**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) from PubMed Central Open Access articles (see [`PROVENANCE.csv`](PROVENANCE.csv) for full author, journal, and DOI attribution).
