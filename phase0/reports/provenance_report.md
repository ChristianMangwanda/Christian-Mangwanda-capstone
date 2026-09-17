# Phase 0 provenance and acceptance report

Generated: 2026-08-17T17:40:29.347760+00:00

## Cohort

- Official cleaned rows: 2,208
- Eligible study rows: 1,489
- Analysis groups: 1,441
- Confirmed duplicate clusters: 0
- Sources: ARIA=109, RFMiD=1230, STARE=150
- Target positives: DR=495, NORMAL=493, ODC=263, MH=169, DN=162

## Acceptance checks

- PASS: Cohort contains exactly 1,489 images.
- PASS: Every cohort path resolves to exactly one local image.
- PASS: Image IDs and SHA-256 values are unique.
- PASS: Every target value is binary and every cohort row has a positive target.
- PASS: Every outer test, inner-validation, fit, and training subset has both target values.
- PASS: Analysis groups do not cross outer or inner split boundaries.
- PASS: Every fold contains exactly 1,044 fit-eligible images.
- PASS: Nested subset files follow the experiment sizes and seeds.

## Important provenance limitation

The official MuReD CSV files provide image IDs and labels but no subject field. ARIA subject IDs are derived from the documented filename structure. STARE and RFMiD use the image ID as the base group key, as required when a source subject identifier is unavailable.
