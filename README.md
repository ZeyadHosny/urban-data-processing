# Urban Data Processing

Python pipeline that cleans, enriches and integrates Philadelphia 311 service requests (2025) with the Yelp Open
Dataset, then analyzes complaints by ZIP code, by equal-area cell and near business categories.

## 1. Data

Raw data is not stored in this repository. Place the files as follows:

```text
data/raw/Philadelphia_311_2025.csv
data/raw/yelp_dataset/yelp_academic_dataset_business.json   (also review, tip, checkin, user)
```

**311 requests**

1. Open the [OpenDataPhilly 311 page](https://opendataphilly.org/datasets/311-service-and-information-requests/).
2. Under "Resources", download "311 Requests for 2025 (CSV)". It arrives as `public_cases_fc.csv`.
3. Rename it to `Philadelphia_311_2025.csv` and move it to `data/raw/`.

The link runs a live query on the city's current data, which is updated daily. The requests themselves (those made in
2025) stay the same, but their details keep changing: in our copy, 24,853 requests had been updated during 2026 and
32,061 were still open. A later download will show different statuses and closing dates, and possibly a slightly
different row count if the city removes or corrects records. Our copy was downloaded on 24 November 2026 and has
518,841 rows.

**Yelp Open Dataset**

1. Open [yelp.com/dataset](https://www.yelp.com/dataset) and read the Dataset User Agreement (also included in the
   download); the data may not be committed or redistributed.
2. Click "Download JSON" to get `Yelp-JSON.zip` (4.3 GB).
3. Unzip it, then extract `Yelp JSON/yelp_dataset.tar` with `tar -xf yelp_dataset.tar` (about 18 GB of free disk
   space is needed while extracting; the five JSON files then take 9.3 GB, and the archives can be deleted).
4. Copy the five `yelp_academic_dataset_*.json` files into `data/raw/yelp_dataset/`.

Only the business and review files are processed; tip, check-in and user files are only inventoried.

## 2. Running the code

Open a terminal in the repository root (the folder with `run.py` and `requirements.txt`).

Requires Python 3.12 (check with `py -3.12 --version` on Windows, `python3.12 --version` on macOS/Linux).

```bash
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# macOS/Linux
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python run.py             # all four phases; writes results/ and runtime.csv
python run.py --from 2    # cleaning and enrichment, then later phases (needs data/raw)
python run.py --from 3    # integration and analysis (needs the Phase 2 files in data/processed and step_counts.csv)
python run.py --from 4    # analysis only (needs the Phase 3 files in data/processed)
python -m pytest          # unit tests
```

A successful full run prints the row and column counts of every step and the time and peak memory of every stage,
and leaves 16 tables in `results/tables/` and 5 figures in `results/plots/`. It took about 4-4.5 minutes on our machine
(Intel Core i7-11800H, 32 GB RAM; Phase 1 and Phase 2 cleaning take most of it), with a peak of about 4.4-4.6 GB of
memory. Parquet datasets go to `data/processed/` (about 0.5 GB; see Outputs). `python -m pytest` uses synthetic data
and needs no download.

**Chunking and sampling.** In Phase 1, we scan all five Yelp JSON-lines files (business, review, tip, checkin, user)
line by line, one record at a time, keeping only inventory and schema summaries. In Phase 2, we read the review file
in chunks of 100,000 records, scanning every record and keeping only reviews of in-scope businesses. The Yelp business
file and the 311 CSV are read whole. Tips, check-ins and users are only inventoried. No sampling is used: scope
filtering and cleaning decide which records enter the analysis.

**Parameters.** The main settings below are constants at the top of `run.py` and are checked before any phase
starts. These defaults were used for the reported results. After changing a value, rerun from the earliest phase
shown below; every later phase also runs.

| Parameter | Default | Used for | Rerun from |
|---|---|---|---|
| `LABEL_SIMILARITY_THRESHOLD` | 0.95 | Normalize service names, complaint types and business category labels by string similarity | `--from 2` |
| `SWAP_BOUNDS` | lat 39.87433–40.13702, lon −75.27983 to −74.95795 | Swapped-coordinate check | `--from 2` |
| `OUTSIDE_PHILADELPHIA_M` | 1000 | Outside-Philadelphia rule (m) | `--from 2` |
| `MAX_DUPLICATE_SPREAD_M` | 100 | R3 duplicate listings (m) | `--from 2` |
| `LOCAL_TIMEZONE` | America/New_York | R2 calendar day | `--from 2` |
| `REVIEW_CHUNK_SIZE` | 100_000 | Review records per chunk | `--from 2` |
| `MIN_DF`, `TOP_KEYWORDS` | 5, 10 | Minimum businesses containing a review term; maximum keywords kept per business | `--from 2` |
| `RADIUS_M`, `EVIDENCE_RADII_M` | 200, (25, 50, 100, 150, 200) | A/C search radius and Phase 4 heatmap wording; radii evaluated in the evidence table (m) | `--from 3` |
| `SIMILARITY_TIE_TOLERANCE` | 1e-12 | Strategy B ties | `--from 3` |
| `MATCH_BATCH_SIZE` | 20_000 | Complaints per radius-search batch | `--from 3` |
| `TOP_ZIPS`, `HEXBIN_WIDTH_M`, `MAP_ZIP_LABELS` | 10, 400, 5 | ZIP bars shown; hexagon width (m) for the map and density analysis; ZIP labels on the map | `--from 4` |
| `MEMORY_SAMPLE_SECONDS` | 0.1 | Memory sampling interval (s) | Any run; a full run updates `runtime.csv` |

Two more constants set the non-complaint removal in Phase 2 (`--from 2`):

- `NON_COMPLAINT_SERVICE_NAMES = ("information request",)`: normalized service names to remove
- `NON_COMPLAINT_SERVICE_TYPES = ("service not needed",)`: normalized service types to remove

Editable rule files (read at the start of every run):

- `pipeline/common/column_names.csv`: standard column names (`--from 2`)
- `pipeline/cleaning/complaint_labels.csv`: fixed complaint labels and manual mappings (`--from 2`)
- `pipeline/cleaning/missing_value_rules.csv`: missing-value strategy per column (`--from 2`)
- `pipeline/analysis/heatmap_complaint_types.csv`: the complaint types shown in the heatmap (`--from 4`)

## 3. Outputs

`run.py` generates these files locally; they are not stored in the repository.

**Tables (`results/tables/`)**

| File | What it shows |
|---|---|
| `inventory.csv` | Size (MB = 1,000,000 bytes), records and fields of each raw file |
| `schema_311_columns.csv` | Expected vs actual 311 columns |
| `schema_311_vs_yelp.csv` | Corresponding 311 and Yelp fields and the Yelp JSON types |
| `step_counts.csv` | Rows and columns before and after each step |
| `location_checks.csv` | Values changed, made missing or flagged by the coordinate, ZIP and outside-Philadelphia checks |
| `missing_values.csv` | Missing values per column before and after, and the strategy used |
| `complaint_labels.csv` | Each original complaint label, its final label and how it was decided |
| `complaint_ngrams.csv` | Each complaint type as a key phrase: requests and share of all cleaned requests |
| `time_coverage.csv` | Records and date range of each cleaned table; closed businesses |
| `radius_evidence.csv` | Per radius (25-200 m): same-address pairs within it (of 12,994), addresses whose median pair distance is within it (of 3,061), complaints with a business within it (of 220,185) and Strategy A pairs |
| `strategy_comparison.csv` | Matched complaints (count and % of all 220,185) and output rows of strategies A, B and C |
| `zip_counts.csv` | Complaints and businesses per ZIP code; a count is missing (not 0) where the ZIP is absent from that table |
| `zip_correlation.csv` | Spearman rho, nominal p-value and number of ZIP codes (the 51 present in both tables) |
| `density_correlation.csv` | Business density vs complaint frequency in 400 m hexagonal cells: cells used, Spearman rho and nominal p-value |
| `group_type_shares.csv` | Per category group: businesses, distinct complaints within 200 m of them, and each complaint type's share |
| `runtime.csv` | Seconds and sampled peak memory (MB) of each stage in the last full run |

**Figures (`results/plots/`)**

| File | What it shows |
|---|---|
| `zip_hotspots.png` | The 10 ZIP codes with the most complaints |
| `complaint_hexbin.png` | Number of complaints per 400 m hexagonal cell, with the 5 ZIP codes with the most complaints labelled |
| `zip_correlation.png` | Business count vs complaint count per ZIP code |
| `density_correlation.png` | Businesses per km² vs complaints per 400 m hexagonal cell |
| `group_type_shares.png` | Shares of 10 complaint types among complaints within 200 m of each of the 21 category groups |

**Datasets (`data/processed/`)**

| File | One row per | What it holds |
|---|---|---|
| `complaints_integrated.parquet` | Cleaned complaint | The integrated dataset: cleaned 311 fields plus match flags and counts of businesses (A, C) or category labels (B) |
| `businesses_enriched.parquet` | In-scope business | Cleaned Yelp metadata and category groups |
| `review_keywords.parquet` | Business with retained reviews | Up to 10 top TF-IDF review keywords (word stems) |

Businesses and keywords join on `business_id`. `strategy_a_links.parquet` and `strategy_c_links.parquet` link complaints
(`service_request_id`) to businesses (`business_id`); `strategy_b_mapping.parquet` maps complaint types
(`service_type`) to category labels. The other Parquet files hold cleaned complaints and reviews.

**Reading the results**

- The 311 data has no narrative complaint descriptions (`subject` is empty and `status_notes` holds outcome labels),
  so the normalized complaint types serve as the description proxy in `complaint_ngrams.csv`.
- Yelp reviews run from 2005 to 2022 and some businesses have closed; Yelp is used as a proxy for the long-term
  business environment around the 2025 complaints.
- The study area is approximate: Yelp businesses in Pennsylvania with a 191xx ZIP code. Neither dataset includes the
  city boundary, so businesses more than 1 km from every valid 2025 311 point are treated as outside Philadelphia
  and removed.
- Information Requests and "Service Not Needed" records are not complaints and are removed from the 311 data.
- Duplicates: R1 removes 311 rows identical except their IDs (one request entered twice); R2 treats the same
  service name and type at the exact same point on the same local day (America/New_York) as one event and keeps the
  earliest; R3 merges Yelp listings with the same name, address and ZIP when all lie within 100 m (merged groups are
  at most about 68 m apart, the next group 348 m), keeping the open listing, then more reviews, then the smallest ID,
  and moves their reviews to it; R4 removes exact review copies. R2 can merge separate same-day events and split one
  event at midnight.
- Integration: A links a complaint to every business within 200 m by haversine (great-circle) distance, so no map
  projection is needed; 200 m is the evaluated radius with a margin above 95% of same-address complaint-business
  pairs (150 m: 95.01%, 200 m: 96.54%; `radius_evidence.csv`). B keeps, for each complaint type, the top-scoring
  category label by TF-IDF cosine (ties kept), without location; C keeps A's nearby businesses whose labels share a
  word with the complaint type, ranked by score, then distance, then ID. A gives the most matches, C the strictest.
- Matches are associations by distance (A) or shared words (B, C), not causes or responsibility; B and C match words,
  not meaning.
- Category groups overlap: one business, and one complaint, can count in several groups.
- All findings are descriptive: ZIP hotspots, category shares and both correlations. The figures show Spearman rho
  only; the tables also keep the nominal p-values, which assume independent areas (nearby ZIP codes and cells are not
  independent), so no result is claimed as statistically supported. Counts per ZIP code are not densities.
- Business density is measured in equal-area cells, because the data has no ZIP areas: one grid of 400 m hexagons
  (flat side to flat side, 0.1386 km² in local metre coordinates, so ground areas are approximate) covers all cleaned
  complaints and businesses. Density = Yelp-listed businesses per km²; complaint frequency = 2025 complaints per cell.
  Only cells with at least one complaint or Yelp listing are used; a zero means no retained record, not necessarily
  no business or problem. Cells only partly covered by the study area (for example at the city edge) still use the
  full hexagon area, and results depend on the cell size and grid position.
- Each stage's runtime and sampled peak memory of the Python process are reported in seconds and MB (1,000,000
  bytes), with memory sampled every 0.1 seconds and at the start and end of each stage; memory includes the nonzero
  Python and library baseline and data kept from earlier stages, and brief peaks between samples may be missed.
  `runtime.csv` describes the last full run; partial runs leave it unchanged.

## Structure

```text
pipeline/
  common/         shared helpers: files, counts, timing, distances, hexagon grid, text
  acquisition/    dataset inventory and schema checks
  cleaning/       scope, complaint types, location, duplicates, missing values
  enrichment/     complaint phrases, review keywords, business categories
  integration/    geospatial, feature-based and hybrid matching
  analysis/       ZIP hotspots, business count and density vs complaints, category patterns
data/
  raw/            input files (not committed)
  processed/      Parquet datasets (not committed)
results/
  tables/         result tables (CSV)
  plots/          figures (PNG)
```

Coding conventions: see `CONTRIBUTING.md`.
