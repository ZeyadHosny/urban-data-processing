# Urban Data Processing

Python pipeline that cleans, enriches and integrates Philadelphia 311 service requests (2025) with the Yelp Open Dataset.

**Status:** Phases 1-3 (acquisition, cleaning and enrichment, integration) are implemented; analysis is in progress.

## Data

Raw data is not stored in this repository.

- **311:** download "311 Requests for 2025 (CSV)" from
  [OpenDataPhilly](https://opendataphilly.org/datasets/311-service-and-information-requests/)
  and save it as `data/raw/Philadelphia_311_2025.csv`. The export is updated daily; this project uses the copy
  downloaded on 24 Nov 2026 (518,841 rows).
- **Yelp:** request the [Yelp Open Dataset](https://www.yelp.com/dataset), accept its terms and extract the
  `yelp_academic_dataset_*.json` files into `data/raw/yelp_dataset/`. Only the business and review files are
  processed; the others are inventoried. Do not commit or redistribute these files.

## Setup

Requires Python 3.12.

```bash
py -3.12 -m venv .venv            # macOS/Linux: python3.12 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

`python run.py` runs the implemented phases; `--from N` (2 or 3 so far) reruns phase N and the later phases.

```bash
python run.py                     # full pipeline
python run.py --from N            # rerun from phase N (2 or 3; 3 needs the saved Phase 2 outputs)
python -m pytest                  # tests
```

## Structure

```text
pipeline/
  common/         shared helpers: files, counts, timing, distances, text
  acquisition/    dataset inventory and schema checks
  cleaning/       scope, complaint types, location, duplicates, missing values
  enrichment/     complaint phrases, review keywords, business categories
  integration/    geospatial, feature-based and hybrid matching
  analysis/       ZIP hotspots, business-complaint correlation, category patterns
data/
  raw/            input files (not committed)
  processed/      intermediate Parquet files (not committed)
results/
  tables/         result tables (CSV)
  plots/          figures (PNG)
```
