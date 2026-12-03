# Healthy-eye data acquisition audit

Reviewed: 4 December 2026. Scope: source documentation review, not an image-level audit.
No new images have been downloaded, clinically relabeled, or merged into the existing splits.

## Problem

The existing EDA reports all 649 Normal images as 41–89 pixel square thumbnails, while disease images have substantially different resolutions and framing. Resizing everything to 224 x 224 does not remove this source cue. Adding healthy photos from just one new source can introduce another source cue. Seek comparable capture diversity in both healthy and abnormal classes.

Keep usable low, medium, and high quality photos. Quality and disease labels are separate fields. A healthy eye can have an unusable photo; an unusable photo must never imply a healthy eye.

## Sources checked

| Source | Evidence | Access and label limitations | Decision |
| --- | --- | --- | --- |
| Soleimani Laboratory healthy controls, Diagnostics 2026 | Study reports 1,240 smartphone anterior-segment photos of clinically normal eyes, across devices and lighting. | No public image archive or dataset reuse license verified. Article directs further inquiries to authors. Actual images, capture protocol, clinical criteria, participant grouping and permission still need checking. | Priority access inquiry candidate; not approved for ingestion. |
| Eye Home Clinic, Informatics 2025 | Self-captured phone photos with clinician-reviewed usability and normal/abnormal labels; closely matches AURORA's capture flow. | Data may be available by request; explicitly not public because of privacy and ethics restrictions. | Priority research access inquiry candidate. |
| UFPR-Periocular | Official page reports 1,122 subjects, 196 phone devices, variable lighting and blur, subject-based protocols. | Identity/eye annotations do not establish ocular health. Academic non-commercial access requires an agreement signed by an authorized institutional representative; student signatures are not accepted. | Possible capture/quality research only after permission. Never auto-label Normal. |
| Eye Disease Image Dataset, Mendeley s9bfhswzjb.1 | Companion paper distinguishes nine fundus classes, including Healthy, from anterior Pterygium images. | The Healthy class is fundus imagery rather than the required external-eye modality. | Exclude Healthy class from AURORA anterior training. |

Sources:
- Soleimani study: https://www.mdpi.com/2075-4418/16/13/2076 (Methods and Data Availability).
- Eye Home Clinic: https://www.mdpi.com/2227-9709/12/1/2 (Methods and Data Availability).
- UFPR official page: https://web.inf.ufpr.br/vri/databases/ufpr-periocular/
- Mendeley dataset: https://data.mendeley.com/datasets/s9bfhswzjb/1
- Companion paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11528549/

A paper's open-access license is not proof that its underlying patient images are openly licensed.
No checked candidate is yet verified as an immediately downloadable, openly reusable replacement for Normal.

## Acquisition and review sequence

1. Obtain access and written terms from a clinical source, or establish consented collection with an ophthalmology collaborator. Do not infer disease labels from search keywords, filenames or appearance alone.
2. Preserve original files in a separate incoming dataset. Record source URL/version, permission, acquisition date and checksum before any conversion.
3. Scan every file for decoding failures, dimensions, format, orientation, exact duplicates and perceptual similarities. Quarantine failures and suspected duplicates for review; retain their audit records.
4. Review modality and framing. Separate external eye, slit-lamp, fundus, screenshots and illustrations. Flag watermarks and treatment-related visual cues that could become shortcuts.
5. Record quality independently: usable low / medium / high, unusable, or pending review. Record reasons such as blur, occlusion, lighting and insufficient visible detail. Define usability with the clinical reviewer and intended task, rather than a universal pixel threshold.
6. Require clinician verification for Normal/abnormal labels and document what Normal means. A normal-looking photo does not rule out all eye disease. Preserve uncertain labels as uncertain.
7. Group images by participant before splitting; keep both eyes, repeated visits and related images together. If participant identity cannot be recovered, document that limitation rather than claiming patient independence.
8. Compare sources and classes for resolution, aspect ratio, compression, framing, age/device coverage where provided, and quality distribution. Avoid treating one source as synonymous with Normal.
9. Freeze a separate real-phone evaluation cohort before model tuning. Report performance by quality and source, with confidence intervals and class support. Keep unusable photos for quality-gate evaluation instead of assigning disease labels to them.

## Minimum manifest fields

image_id, original_path, source_dataset, source_version, source_url, license_or_permission_reference, sha256, participant_id, eye_side, visit_id, width, height, modality, clinical_label, label_definition, label_provenance, reviewer_id, review_status, quality_grade, quality_reason, duplicate_group, split, exclusion_reason

Use missing values explicitly where information is unavailable. Never fabricate participant IDs or clinical labels.

## Access inquiry draft (not sent)

We are a student team at VIT Bhopal developing AURORA, a research prototype for smartphone anterior-eye screening. We would like to ask whether deidentified smartphone images of clinically normal and abnormal eyes can be shared for academic research.

Could you confirm permitted training/evaluation use, any publication or redistribution restrictions, the clinical definition and verification of labels, capture devices and attachments, participant/eye identifiers for independent splits, and availability of usable and unusable photo-quality annotations? We can work through our institutional supervisor and follow the required data agreement.

## Completion criteria before training on expanded data

- Access terms verified and recorded.
- Images actually scanned and reviewed; source-level review alone is insufficient.
- Clinical and quality labels kept separate.
- Participant grouping available, or limitations explicitly recorded.
- Normal/disease source and quality confounding checked.
- An untouched phone evaluation cohort reserved.

This document defines the next acquisition step; it does not certify any source images or model performance.

## Follow-up evidence from the implementation phase

The earlier statement that no checked candidate has a public reusable download has been superseded by a newly identified candidate: [External Eye Photographs for Screening Referable Blepharitis](https://data.mendeley.com/datasets/bp37vw4z8d/1), TaeKeun Yoo, 2025, DOI 10.17632/bp37vw4z8d.1. The publisher lists CC BY 4.0 and the live file list exposes normal.zip (15.9 MB) and blepharitis.zip (24.2 MB). Capture is web-sourced. Actual image quality, clinical label provenance, and overlap with AURORA remain unverified. The browser's archive and individual-file download attempts timed out; terminal file access returned HTTP 403. No new images from this candidate were received.

A second source, [Shao et al., 2026](https://www.nature.com/articles/s41597-026-08179-y), provides clinically assessed eyelid images through Synapse under a signed DUA and certified account. Acquisition uses Canon/Sony cameras and standardized lighting; Normal eyelid is a structural eyelid definition, not a comprehensive healthy-eye diagnosis. It is an adjacent-task source rather than verified smartphone evaluation data.

The original Kaggle archive was successfully downloaded and independently machine-audited. See reports/primary_intake_summary.json and docs/data_phase_status.md. The audit reconfirms the Normal-resolution confound. The pipeline's clinical and quality review fields remain pending; machine scanning does not certify disease labels.

## Public-only scope completed

Public acquisition now uses three checksummed Kaggle archives, including an expanded five-class collection. The Mendeley download problem does not block this public research workflow. See `public_data_pipeline.md`, `public_data_card.md`, and `../reports/public_data/v1/README.md`. Restricted clinical leads remain outside the current scope.
