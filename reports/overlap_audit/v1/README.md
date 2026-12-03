# Public-data reliability and overlap audit

Audit baseline: commit `3b16028740f845c904102af248cc93c6e7a28468`. Original dataset: `data/public_raw/primary` (2,298 images). Incoming datasets: Mobile (4,018) and Conjunctivitis (1,357). The Conjunctivitis audit uses both Primary and Mobile as references (6,316 source records, including their overlap).

The standalone intake audit was run against actual raw image files, not inferred from earlier pair counts. Every incoming image and reference image decoded successfully. Across the three sources there are 7,673 source image records. These are not 7,673 independent eyes or unique photographs.

| Incoming source | Images | Byte-identical overlap: unique incoming images | Near-only candidate images beyond exact matches | Any reference-match images |
| --- | ---: | ---: | ---: | ---: |
| Mobile vs Primary | 4,018 | 2,298 | 42 | 2,340 |
| Conjunctivitis vs Primary + Mobile | 1,357 | 0 | 55 | 55 |

The Mobile archive repeats every original source image. It must not be treated as an independent external test set. The Conjunctivitis source's 55 near-match candidates require visual review; a small dHash distance is not proof of duplication or a shared patient. Both incoming collections also contain within-source duplicates/candidates, recorded separately in their summary JSON files.

## Counting correctly

One incoming image can match several reference files. Mobile produced 2,300 exact reference *pairs* involving 2,298 unique incoming images, plus 610 near-candidate reference pairs. Of its 464 incoming images with at least one near-candidate partner, many also have an exact partner; only 42 are additional to the exact-overlap set. Conjunctivitis produced 150 near-candidate reference pairs involving 55 incoming images. Do not add pair counts or overlapping category counts to infer image exclusions.

This audit enumerates pair matches. The public pipeline's duplicate report also records representative grouping edges, so its edge counts need not equal this audit's all-pair counts. Their existence is an audit trail, not an independent clinical finding.

## Reliability verification

- All 5,375 incoming records agree with the prior independent public pipeline inventory on file/pixel hashes, dimensions, decoding status and both perceptual hashes.
- Exact/pixel overlap sets were checked for all incoming images using independent set intersection.
- Near-match indexing was compared against brute-force reference comparisons for a fixed sample of 128 incoming images from each source: 294,144 Mobile comparisons and 808,448 Conjunctivitis comparisons, with no disagreements.
- The actual image scans passed with zero decoding failures. No raw image was edited or deleted; existing research splits were not reassigned.
- All 28 targeted regression tests passed (15 standalone audit tests and 13 public pipeline tests).

This is evidence for the implemented technical checks. It does not measure clinical label accuracy, patient independence, or duplicate recall across arbitrary crops, rotations or appearance changes. No image-quality or disease model was evaluated. Clinical image usability remains unreviewed.

## Audit fixes included

The standalone audit now composites transparency consistently with the public pipeline, detects identical decoded pixels across different encodings, rejects overlapping/self-reference roots, empty references and reference symlinks, separates pair counts from unique incoming-image overlap, and uses a four-band candidate index rather than comparing every image to every other image. Every candidate's actual Hamming distance is checked after lookup. The supported distance is 0–3.

## Reproduce

Use the checksummed public archives and raw folders prepared by `scripts/run_public_data_pipeline.py`. Choose fresh output directory names when repeating audits; previous reports are preserved.

```bash
python scripts/audit_incoming_data.py \
  --registry configs/public_data.json --source-id mobile \
  --incoming data/public_raw/mobile --reference data/public_raw/primary \
  --output reports/intake/reliability_mobile_v1

python scripts/audit_incoming_data.py \
  --registry configs/public_data.json --source-id conjunctivitis \
  --incoming data/public_raw/conjunctivitis \
  --reference data/public_raw/primary --reference data/public_raw/mobile \
  --output reports/intake/reliability_conjunctivitis_v1

python scripts/verify_overlap_audits.py --output reports/overlap_audit/reproduced

python -m unittest discover -s tests -p test_intake_audit.py -v
python -m unittest discover -s tests -p test_public_data_pipeline.py -v
```

Detailed manifests, review sheets and candidate pairs are generated under the ignored `reports/intake/` directory. Aggregate summaries and independent verification are committed here, with hashes of the full local evidence in `verification.json`. The audit's strict `training_ready=false` flag belongs to the optional clinical review workflow; it does not reverse the public research preparation status or confer clinical validation.
