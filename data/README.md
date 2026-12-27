# Dataset metadata and split manifest

This repository tracks the canonical label/path table and the validation
cross-validation manifest used by the experiment and ensemble scripts:

- `unified_xray_mri_label.csv`
- `ensemble_cv/validation_grouped_stratified_4fold_repeats5_seed42-46.json`

The CSV contains record IDs, KL grades, and MRI/X-ray paths. Keep these files
inside the authorized research repository. MRI volumes and raw X-ray images
are not tracked; provide them locally under the paths in the CSV or pass their
locations to the relevant commands.
