# PSCEF for autoimmune drug repurposing

Positive Support Calibrated Evidence Fusion (PSCEF) combines three complementary ranking experts: source-disease Qwen3-Embedding-8B literal-text logistic regression, source-disease TF-IDF logistic regression, and cached DeepSeek plausibility scores. Three known positive target-disease examples (`k = 3`) weight the experts via upper-tail percentile ranks without treating unobserved associations as verified negative calibration examples. Query labels never enter calibration.

## Research scope

The study spans **13 MONDO-aligned autoimmune and specialty disorders** (**58,201** drug–disease candidate pairs, **198** mapped DrugBank/Hetionet reference indications) in the archived 4,477-drug approved-flag universe:

1. **Primary six-disease benchmark (`v1.0.0`, retained unchanged):** type 1 diabetes mellitus (T1D), multiple sclerosis (MS), ankylosing spondylitis (AS), systemic lupus erythematosus (SLE), rheumatoid arthritis (RA), and psoriatic arthritis (PsA) — **26,862 pairs**, **144 mapped positives**. Includes common-graph adaptations of TxGNN, TxGNN-Qwen, REDDA, R-GCN, DistMult, ComplEx, RotatE, K-Paths, and LLaDR.
2. **Second-revision validation & audits (`v1.1.0`, new):**
   - **Out-of-sample external cohort:** seven previously uninspected rare and specialty autoimmune diseases (pemphigus, dermatitis herpetiformis, systemic sclerosis, serum sickness, myasthenia gravis, autoimmune hemolytic anemia, and thyrotoxicosis) — **31,339 pairs**, **54 mapped positives**, evaluated with strictly frozen settings (`τ = 4, β = 1, k = 3`).
   - **Controlled prior-knowledge & graph-retrieval ablations:** names-only, complete graph-evidence removal (uniform no-path template), literature-augmentation removal (static DRKG only), uniform edge cost with hub-degree penalty, and 1/5-path budgets across all 26,862 primary pairs (30 support draws).
   - **Clinical pharmacology & PU audits:** Category A/B/C classification of all 198 mapped positive labels (identifying organ-complication/prophylactic records such as ramipril in T1D), clean-label sensitivity (`136` primary A+B therapies), adjudication of the top 10 unlabelled candidates per primary disease (`60` pairs, identifying September 2024 FDA-approved bimekizumab in PsA), and SCAR positive–unlabelled (PU) sensitivity analyses.
   - **Statistical & adapter diagnostics:** leave-one-disease-out (LODO) influence table, 25-cell `τ × β` sensitivity grid, 30-draw weight dispersion and support-composition analysis, empirical K-Paths connected/fallback path counts, filtered MRR denominators (`P_d − k`), and 6,000-permutation chance-level AP references.

Unobserved pairs are unlabelled rather than clinically ineffective. The scores prioritize hypotheses under heterogeneous transfer; they do not establish clinical efficacy or superiority over every fully tuned external system.

## Core usage

```python
from experiments_v3.pscef import fuse_scores
result = fuse_scores(expert_scores, positive_support_indices)
rank_scores = result['scores']
expert_weights = result['weights']
```

Rows are candidates, columns are experts, and larger expert scores mean stronger ranking preference. Positive supports are unique row indices. The core has no query-label parameter. Softmax weights quantify relative positive-support rank evidence, not calibrated probabilities of expert correctness.

## Reproduce primary benchmark (`v1.0.0`)

Use Python 3.10 with the recorded environment. The cached primary evaluation requires no API keys:

```text
python experiments_v3/evaluate.py
python experiments_v3/extra_analyses.py
python experiments_v3/verify.py
python experiments_v3/figures.py
python experiments_v3/figure1.py
```

For retraining graph/KGE comparators, run `python fetch_upstream.py` to retrieve exact recorded upstream commits (see `experiments_v3/protocol/`). Vendor code is not redistributed here.

## Reproduce second-revision diagnostics & figures (`v1.1.0`)

All R2 numerical tables and clinical-audit CSVs are tracked directly in `experiments_r2/results/`. Diagnostics and publication figures (`Figure4`, `Figure5`, and color `TOC`) run from saved caches without API calls:

```text
python experiments_r2/step2_diagnostics.py
python experiments_r2/audit_external7_labels.py
python experiments_r2/step5_clinical_and_pu_audit.py
python experiments_r2/make_r2_figures.py
```

Regenerating new external-disease or ablation embeddings/scores (`embed_siliconflow.py`, `score_deepseek_r2.py`, `score_deepseek_extra.py`) requires `EMBEDDING_API_KEY` (SiliconFlow `Qwen/Qwen3-Embedding-8B`, verified `0.99984–0.99988` cosine parity with cached primary vectors) and `DEEPSEEK_API_KEY` (`deepseek-flash`) supplied via environment variables only. Never commit API keys.

## Repository layout

- `experiments_v3/pscef.py`: standalone ranking/calibration rule.
- `experiments_v3/protocol/` & `experiments_v3/results/`: primary frozen protocol, commits, splits, metrics, and verification.
- `experiments_r2/`: R2 scripts (`prepare_r2_items.py`, `run_qwen_tfidf_r2.py`, `step2_diagnostics.py`, `step5_clinical_and_pu_audit.py`, `audit_external7_labels.py`, `make_r2_figures.py`, and API wrappers).
- `experiments_r2/protocol/`: external cohort coverage (`external7_coverage.json`) and ablation dataset counts (`r2_dataset_summary.json`).
- `experiments_r2/results/`: all 22 R2 numerical, ablation, external-cohort, clinical-label, and PU-audit CSV tables.
- `figures/`: publication-ready figures (`Figure1–Figure5` and redesigned full-color `TOC`).
- `MANIFEST_SHA256.json`: integrity checksums for all tracked files.

## Key results at a glance

### Primary 6-disease benchmark (`26,862` pairs)

| Method | Macro AP (3 matched draws) |
| --- | ---: |
| PSCEF | 0.552 |
| Reciprocal rank fusion, same experts | 0.463 |
| Indication frequency | 0.441 |
| REDDA adaptation | 0.409 |
| Qwen regression with supports | 0.395 |
| RotatE adaptation | 0.376 |
| TxGNN adaptation | 0.300 |
| LLaDR adaptation | 0.155 |

Across 30 support draws, PSCEF macro AP is **0.541** (clean Category A+B disease/symptom labels excluding 8 complication/adjunct records: **0.578**). Excluding T1D reverses the five-disease mean AP ordering relative to RRF (**0.499** vs. **0.538**, difference **-0.039** over 3 seeds; **-0.029** over 30 draws).

### Controlled evidence & retrieval ablations (`26,862` pairs, 30 draws)

| Variant | PSCEF AP (3 experts) |
| --- | ---: |
| Full literal evidence (default) | 0.541 |
| Uniform cost + hub-degree penalty | 0.550 |
| Path budget: max 5 paths | 0.530 |
| Path budget: max 1 path | 0.494 |
| Graph-evidence removed (no-path template) | 0.473 |
| Names-only (bare entity names) | 0.468 |
| Static DRKG only (no GLM edges) | 0.461 |

### External 7 rare & specialty autoimmune diseases (`31,339` pairs, frozen settings, 30 draws)

| Method | Macro AP | AUROC | Recall@10 |
| --- | ---: | ---: | ---: |
| RRF (same three experts) | 0.332 | 0.960 | 0.369 |
| PSCEF (frozen) | 0.288 | 0.962 | 0.393 |
| Qwen literal LR | 0.179 | 0.896 | 0.237 |

In pharmacologically distinct **myasthenia gravis** (near-zero overlap with source drugs), PSCEF rescues negative transfer (**AP 0.114** vs. **0.021** for RRF). Across glucocorticoid-sharing tasks (pemphigus, dermatitis herpetiformis, serum sickness), unweighted RRF achieves higher macro AP.

## Releases & downloads

- **[v1.1.0 release (R2 supplement)](https://github.com/hezihao22/pscef-autoimmune-drug-repurposing/releases/tag/v1.1.0):** `PSCEF-R2-reproducibility-supplement-v1.1.0.zip` (R2 scripts, all 22 result CSVs, metadata JSONs, cached `r2_deepseek_scores.json`, and updated figures) + `RELEASE_v1.1.0_SHA256.txt`.
- **[v1.0.0 release (primary archive)](https://github.com/hezihao22/pscef-autoimmune-drug-repurposing/releases/tag/v1.0.0):** `PSCEF-reproducibility-v1.0.0.zip` (primary code plus large cached Qwen/DeepSeek arrays and model checkpoints) + `RELEASE_SHA256.txt`.

*Note: New SiliconFlow `Qwen/Qwen3-Embedding-8B` embedding arrays (~575 MB) are omitted from the lightweight v1.1.0 supplement; all reported R2 tables, diagnostics, and figures reproduce directly from the included CSVs and cached DeepSeek scores.*

Record-level raw-abstract manual-review materials, full source abstracts, private manuscript correspondence, authoring scripts, and credentials are excluded.

## License and attribution

New project code is MIT-licensed. Dataset records and derived data retain their source-specific terms, including noncommercial terms; the MIT license does not relicense them. See `DATA_SOURCES.md` and `THIRD_PARTY_NOTICES.md` before reusing data or external implementations.

## Citation

Use `CITATION.cff` to cite the software (v1.1.0, 2026-12-27). No journal acceptance or article DOI is claimed.
