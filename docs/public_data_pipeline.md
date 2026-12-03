# Public-data research pipeline

Scope: acquisition, representation, EDA, cleaning, splitting and preprocessing using public archives only. Public source annotations are retained as **upstream research labels**; no private collection, institutional agreement or independent clinical review is required to reproduce this research preparation. This does not turn the labels into verified diagnoses.

## Reproduce from a fresh clone

Run commands at the repository root. A CPU is sufficient.

```bash
python -m venv .venv
source .venv/bin/activate
# fish: source .venv/bin/activate.fish
python -m pip install -r requirements-data.txt
python scripts/run_public_data_pipeline.py --report reports/public_data/reproduced
```

This downloads exactly the three pinned ZIP versions in `configs/public_data.json` (approximately 700 MB compressed total), verifies SHA-256, validates every ZIP member, extracts into `data/public_raw/`, inventories images, groups exact/pixel/perceptual duplicates across sources, assigns research splits, writes normalized original-size PNG copies into `data/public_prepared/v1/`, verifies all prepared files and CPU batches, and generates `reports/public_data/v1/`.

The published report directory already exists in a normal clone. To reproduce without overwriting it, specify a new report directory:

```bash
python scripts/run_public_data_pipeline.py --report reports/public_data/reproduced
```

For a second run on a workstation that already has prepared v1 images, also choose a new `--prepared` directory. Cached downloads can be used with `--offline`:

```bash
python scripts/run_public_data_pipeline.py --offline \
  --prepared data/public_prepared/reproduced \
  --report reports/public_data/reproduced
```

Raw image receipts detect later file changes. Existing prepared/report directories are refused. This prevents silent replacement of a published split. New outputs may remain partial if a run fails; retain them for diagnosis and use new output directory names for a rerun. All configured roots must be disjoint. Raw images, downloaded ZIPs and prepared PNGs are excluded from Git.

## Sources and label mapping

| Source | Raw categories | Use |
| --- | --- | --- |
| `orvile/eye-diseases-classification`, version 1 | Cataract, Conjunctivitis, Eyelid, Normal, Uveitis | Original public research source, CC BY 4.0 upstream |
| `orvile/mobile-eye-diseases-classification`, version 1 | Same five folder labels | Expanded public research source, Kaggle states MIT; capture protocol not documented; overlaps original source |
| `revengerdna/conjunctivitis-dataset`, version 1 | Normal, Effected | Auxiliary analysis collection, Kaggle states MIT; Effected maps to UnspecifiedAbnormal |

All source URLs, archive hashes and versions are in the config and acquisition receipts. The uploader's license statement is recorded as evidence, not a certification of rights in each web-sourced image. Known matches retain related-source attribution. The Mobile uploader's MIT statement must not erase attribution and CC BY obligations for images originating in the original dataset. Consult source terms before redistribution or use beyond research. No raw images are republished in Git.

The title "Mobile" alone does not establish smartphone capture. Source metadata does not provide patient IDs. We do not fabricate them. Review of sample photos confirms external-eye content in the inspected examples; it is not an exhaustive clinical label or modality review.

## Dataset representation

`reports/public_data/v1/manifest.csv` represents every supported image, including corrupt, isolated and auxiliary images. Its stable image ID is derived from source ID and source-relative path. It stores:

- Source ID, original path, source URL, publisher-stated license and related-source attribution.
- Original and mapped labels, plus `label_status=upstream_public_label`.
- File checksum and normalized-pixel checksum, flip-aware dHash, original format/mode/orientation and geometry.
- Descriptive luminance, contrast and edge-energy measurements; resolution band and `quality_status=unreviewed`.
- Similarity group, disposition, exclusion reason, split and prepared path.
- An empty participant ID when unknown. Similarity groups are not patient IDs.

No low/medium/high clinical usability grades are guessed from resolution. All decodable resolution bands remain represented. The research split is not filtered by sharpness or brightness; unusable-photo ground truth remains a separate future quality-gate task.

## Cleaning and splits

1. Fully decode images with Pillow. Record decoding failures without modifying originals.
2. Compute byte and normalized-pixel hashes and flip-aware 64-bit dHash candidates (distance <=3). Four hash bands retrieve candidate neighbors; connected components are formed globally across sources before splitting.
3. Quarantine conflicting label groups and upstream `aug_` files. Preserve their metadata. Broad UnspecifiedAbnormal is compatible with a specific abnormal class, but conflicts with Normal. Perceptual matches are conservative candidates, not confirmed identical patients.
4. Keep one deterministic highest-resolution canonical image per eligible similarity group, prioritizing classification sources over auxiliary sources. Other copies remain in the manifest. Only classification sources enter research splits.
5. Split canonical rows per source and label with a fixed seed (70/15/15 targets; rounding changes exact proportions). Since one canonical per group is retained, groups cannot cross train/validation/test.
6. Write RGB, EXIF-oriented PNGs at original geometry. Preserve transparent-image appearance through a white background. Verify prepared pixels equal normalized raw pixels, not only file counts.
7. Iterate every split into 224x224 aspect-preserving letterboxed RGB, ImageNet-normalized NCHW float32 CPU batches. Verify shapes, finiteness and sample counts. This is data preparation only; no training occurs.

Use `configs/public_preprocessing_config.yaml` with existing `aurora.data.create_dataloaders()` for the PyTorch training interface after installing the project's torch/torchvision dependencies. Its train-only augmentations remain separate from deterministic validation/test transforms. The new preparation CLI requires only Pillow, NumPy and Matplotlib.

## Reports

- `README.md`: generated EDA and interpretation.
- `summary.json`: exact counts, dispositions, splits and integrity verification.
- `source_class_statistics.csv`: class/source dimensions and descriptive quality measurements.
- `source_coverage.svg`, `image_properties.svg`: data-only plots; no clinical photos embedded.
- `duplicate_pairs.csv`: candidate relationships for audit/review, not a count of unique removed images.
- `review_queue.csv`: quarantined and auxiliary rows for research inspection.
- `acquisition_receipts.json`: versions, archive bytes, hashes and publisher-stated terms.
- `config_snapshot.json`: exact run configuration.
- `checksums.json`: report-file hashes for detecting changes.

## Validation

```bash
python -m unittest discover -s tests -p test_public_data_pipeline.py -v
python -m unittest discover -s tests -p test_intake_audit.py -v
```

Regression fixtures cover archive traversal/links/budgets, checksum and raw-file tampering, mirrored/pixel duplicates, indexed vs brute-force matching, label conflicts, broad auxiliary labels, corrupt/pre-augmented isolation, low-resolution retention, deterministic splits, normalized batches and deliberate leakage. The committed EDA comes from actual public data, not these fixtures.

## Appropriate interpretation

The public-data engineering phase can be completed with upstream labels. Clinical validation is a later and distinct phase. A prepared research dataset is not evidence that an AI is safe for screening. Unknown patient independence, watermarks, source-specific framing, web-image labels and remaining resolution shortcuts must be reported with any future model results. Do not treat Primary and Mobile as independent external test sets. Do not use auxiliary images as confirmed healthy controls without revisiting the source's scoped labels and provenance.
