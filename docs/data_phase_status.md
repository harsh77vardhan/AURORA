# Superseded by the completed public-data research phase

The historical status below described the clinical-data expansion plan. The current public-only scope is documented in [public_data_pipeline.md](public_data_pipeline.md) and [public_data_card.md](public_data_card.md), with actual run evidence in [the generated EDA](../reports/public_data/v1/README.md). Public upstream labels can be used for research preparation without representing them as independently verified clinical labels.

# Data phase status

Reviewed on 4 December 2026. Branch: docs/healthy-eye-data-audit; PR #1.

## Completed engineering and source work

| Item | Evidence |
| --- | --- |
| Expand source review | Six source decisions in configs/data_sources.json; healthy-eye audit includes access limitations |
| Check public file availability | Mendeley Blepharitis live page exposes Normal and Blepharitis archives and CC BY 4.0; downloads did not complete |
| Download original baseline archive | Kaggle archive: 42,180,520 bytes; SHA-256 recorded in reports/primary_intake_summary.json |
| Independently scan original data | 2,298 readable images, 0 decoding failures; 649 Normal thumbnails confirmed at 41–89 pixels |
| Search exact and mirrored perceptual matches | 282 candidate pairs at dHash distance <=3 or exact byte match; no automatic deletion |
| Implement separate incoming-image audit | Script, review CSV, image checksums, descriptive measurements and explicit blockers |
| Compare incoming and existing images | Repeatable --reference roots for cross-source exact and near-match checks |
| Keep all usable quality bands | Usable low/medium/high accepted equally by field validation; unusable and pending remain separate |
| Preserve review records | Changed checksums rejected; new output directories required; raw images not changed |
| Verify software | Nine standalone unittest regression cases passed; actual primary dataset audited using the CLI |

The 282 figure counts pairs, including augmented originals and mirrored candidates, not unique duplicate images. It is not directly comparable to the earlier EDA's non-mirrored pair counts. No new clinical labels were inferred during this run. No new healthy images were added to training. No new validation/test split was generated.

## Remaining dependencies — whole phase is not complete

| Requirement | Current state | Needed to finish |
| --- | --- | --- |
| Obtain expanded photos | Public candidate downloads timed out; clinical sources restricted | Successful acquisition from the public candidate or permissioned clinical source |
| Image-level audit of new photos | Not possible without files | Decode, checksum, visual modality/quality review and cross-source duplicate comparison |
| Verify health/disease labels | Candidate and existing labels remain upstream claims | Ophthalmology review with scoped labels and provenance |
| Verify clinical-photo usage | Publisher license recorded; clinical access terms pending | Source-specific agreement or verified intended-use terms |
| Independent participant groups | Not established for existing web-sourced dataset | Real grouping keys from data custodians, or documented inability to establish independence |
| Remove Normal/source shortcut | Reconfirmed, unresolved | Matched healthy and abnormal capture diversity plus independent phone evaluation cohort |

## Concrete next acquisition action

Obtain both normal.zip and blepharitis.zip from the public Mendeley candidate so source itself is not identical to the healthy label. Keep this source separate until image-level and clinical review; Blepharitis should not be silently mapped to the broad existing Eyelid category.

For stronger clinical data, the access inquiry draft is ready in docs/healthy_eye_data_audit.md. No email was sent, no account created, and no institutional data agreement signed during this work. These access steps require involvement of the user/institution and data custodians. A request does not guarantee data access.

After data arrives, use docs/data_intake.md. Training remains blocked on reviewed data and evaluation design; passing software checks does not complete the clinical data requirements.
