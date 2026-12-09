# AURORA public research data card

Version: public-v1. Scope: external-eye image research using public datasets only.

## Sources actually acquired

| Public source | Pinned version | Original image records | Publisher-stated terms | Role |
| --- | ---: | ---: | --- | --- |
| orvile/eye-diseases-classification | 1 | 2,298 | CC BY 4.0 | Original classification data |
| orvile/mobile-eye-diseases-classification | 1 | 4,018 | MIT on Kaggle; preserve original CC BY attribution on overlapping images | Expanded classification data |
| revengerdna/conjunctivitis-dataset | 1 | 1,357 | MIT on Kaggle | Auxiliary research only |
| **Total inventory** | | **7,673** | | |

See `configs/public_data.json` for source URLs, archive SHA-256 and mappings, and `reports/public_source_metadata/` for the public API's source metadata at review. Publisher statements and upstream labels are preserved; they are not independent provenance or clinical certifications.

## Representation after cleaning

| Disposition | Records |
| --- | ---: |
| Research-retained canonical images | 2,951 |
| Other members of duplicate/similarity groups | 3,683 |
| Conflicting-label group members | 50 |
| Pre-augmented images isolated (not already conflicting) | 338 |
| Auxiliary canonical images awaiting task/provenance review | 651 |
| **Total** | **7,673** |

Zero images failed full decoding. This is a technical integrity result, not proof that every image is clinically usable. Raw files and all exclusion decisions are preserved. Perceptual matches are conservative candidates; no claim is made that all excluded candidates are clinically identical.

The Mobile archive contains byte-identical copies of all 2,298 original images; source collections are not independent. Global grouping prevents those copies from inflating train/test performance. Exact, normalized-pixel and perceptual candidate relationships can coexist, so pair counts must not be added and interpreted as unique removed images.

## Research split distribution

| Upstream class | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Cataract | 484 | 103 | 103 | 690 |
| Conjunctivitis | 237 | 50 | 50 | 337 |
| Eyelid | 301 | 65 | 65 | 431 |
| Normal | 714 | 153 | 153 | 1,020 |
| Uveitis | 331 | 71 | 71 | 473 |
| **Total** | **2,067** | **442** | **442** | **2,951** |

Splits are deterministic and separated by similarity groups. Patient independence is **unknown**, because source patient IDs are absent. No synthetic balancing is applied. Use train-only augmentation or class weighting in later modeling; never balance validation/test by duplicating images.

## What improved and what remains

The previous cleaned corpus had 1,887 images. This public research release has 2,951 canonical classification images, including 1,020 Normal images. Of the retained Normal images, 648 have a shortest side below 100 pixels and 372 have a shortest side at least 224 pixels. The larger public examples reduce the complete association of Normal with tiny thumbnails, but a substantial resolution shortcut remains. This release does not claim that the bias has been solved.

Normal means the upstream folder label within that source's intended task; it does not certify absence of all ocular disease. Labels are categorical research targets, not green/yellow/red risk labels. The auxiliary Effected category is mapped only to UnspecifiedAbnormal, because it contains filenames naming heterogeneous conditions; it is not forced into the five-class research corpus.

Usable low, medium and high quality photos should all be represented in research. This version records descriptive resolution, brightness, contrast and edge measurements but leaves clinical photo quality unreviewed. It does not manufacture quality grades from image size or delete a photo merely because it is small or dim. Undocumented watermarks, stock-photo appearance, clinical capture equipment, demographic imbalance and repeated subjects can remain. Sample inspection is not a complete modality or clinical-label audit.

## Output files and reproduction

The full source-aware manifest, candidate pairs, review queue, EDA plots, source/class statistics, acquisition receipts and verification results are under `reports/public_data/v1/`. Image files remain outside Git and are reproduced from pinned public downloads. Prepared image copies preserve original geometry and normalized RGB pixels. DataLoader evaluation uses 224x224 aspect-preserving letterboxing and ImageNet normalization.

Use [the pipeline guide](public_data_pipeline.md) for commands and [generated EDA](../reports/public_data/v1/README.md) for the measured distributions. No performance or medical safety conclusion follows from data preparation alone.

## Verification record

Two full real-data runs produced identical image records and split assignments. All 22 targeted regression tests passed (13 public-pipeline checks plus 9 intake checks). Report and pipeline-code checksums are recorded with the release. All 2,951 retained images passed on-disk RGB/geometry/pixel verification and normalized CPU batching, including evaluation determinism. Existing PyTorch preprocessing tests were not run in this environment because torch/torchvision are not installed; public-data preparation has a separate tested CPU batch interface.
