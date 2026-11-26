# Data

This directory holds dataset files across lifecycle stages:

- `raw/`: Unmodified datasets downloaded from original sources:
  - `raw/odir-5k/`: ODIR-5K retinal fundus dataset (baseline experimentation only; not the final smartphone anterior eye dataset).
  - `raw/eye-diseases-classification/`: Primary anterior-segment external eye disease dataset (`Cataract`, `Conjunctivitis`, `Eyelid`, `Uveitis`, `Normal`).
- `processed/`: Cleaned and prepared data ready for splitting or feature extraction.
- `train/`: Training split.
- `val/`: Validation split.
- `test/`: Test split.
