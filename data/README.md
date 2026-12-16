# Portfolio data

The source is the local CSV export of **Dataset of health insurance portfolio**, Sheet1. Obtain an authorized copy and save it as `data/raw/insurance.csv`. Create the raw directory if necessary. Keep the original column names and the 2017–2019 observations. The notebooks check counts and anomalies specific to this release. A sample or a different release will fail those checks.

The original CSV has SHA-256 `7f6edc6d6b7db6de92b457f22a8a7919c83f2d1d9b9c8b2f732444c76fa732e1`. Line endings can affect the checksum.

Run notebooks 01–03 to populate `data/processed/`. Notebook 04 writes models, tuning logs and predictions under that same ignored directory. Start with an empty processed directory when switching datasets to avoid reusing fitted models.

Keep source records, identifiers, predictions and notebook outputs local. The source distribution URL and reuse terms have not been verified.
