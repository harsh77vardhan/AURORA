# Public-data EDA and representation

Generated from actual downloaded public archives by `python scripts/run_public_data_pipeline.py`.

| Source | Original label | Raw images |
| --- | --- | ---: |
| conjunctivitis | Effected | 371 |
| conjunctivitis | Normal | 986 |
| mobile | Cataract | 1181 |
| mobile | Conjunctivitis | 357 |
| mobile | Eyelid | 525 |
| mobile | Normal | 1370 |
| mobile | Uveitis | 585 |
| primary | Cataract | 544 |
| primary | Conjunctivitis | 357 |
| primary | Eyelid | 525 |
| primary | Normal | 649 |
| primary | Uveitis | 223 |

Total: **7,673 images**; readable: **7,673**; decode failures: **0**.

## Research dataset disposition

| Status | Images |
| --- | ---: |
| duplicate_candidate | 3683 |
| research_retained | 2951 |
| quarantined | 388 |
| auxiliary_review | 651 |

## Research split representation

| Upstream label | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Cataract | 484 | 103 | 103 |
| Conjunctivitis | 237 | 50 | 50 |
| Eyelid | 301 | 65 | 65 |
| Normal | 714 | 153 | 153 |
| Uveitis | 331 | 71 | 71 |

![Source coverage](source_coverage.svg)

![Image properties](image_properties.svg)

## Interpretation

Primary and Mobile overlap; they must not be treated as independent evaluation datasets. Exact byte hashes, normalized pixel hashes and flip-aware perceptual candidates were grouped globally before splitting. Conflicting groups and pre-augmented images were isolated. Perceptual candidates may include false positives; their full pair manifest supports review.

Conjunctivitis `Effected` is preserved as `UnspecifiedAbnormal`, not automatically relabeled as Conjunctivitis. That source stays auxiliary because the category includes heterogeneous named conditions and acquisition/label provenance is undocumented.

All decodable images retain original geometry in the raw inventory. No resolution or brightness threshold deletes low quality photos. Quality stays unreviewed until a usable/unusable assessment exists; no fake quality labels are inferred.

The Normal class now includes larger publicly labeled examples in the research corpus, but this does not prove that the resolution shortcut has been removed. The source/class statistics and plots should be checked alongside later source-held-out and resolution-controlled model evaluation.

## Limits

- Labels are upstream public labels, not independently clinician-verified.
- No patient identifiers: similarity-separated splits are not patient-independent.
- Mobile dataset title is not evidence of a documented smartphone capture protocol.
- Source, resolution, watermark and clinical-photo shortcuts remain possible.
- Resolution bands and edge energy describe images; they do not certify usability.

See `summary.json` for exact overlap checks and `manifest.csv` for source attribution, status, group and split for every image.
