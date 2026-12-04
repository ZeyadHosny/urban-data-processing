# Architecture

`run.py` runs four phases in order. Each phase saves its outputs; later phases read them from disk.

```text
data/raw → 1 Acquisition → 2 Cleaning + enrichment → 3 Integration → 4 Analysis
```

## 1. Acquisition (`pipeline/acquisition`)

- Check that raw and processed data are in separate folders and that every raw file exists.
- Read the 311 CSV; scan all five Yelp JSON-lines files line by line: sizes, formats, fields.
- Compare the 311 columns with the expected list and the 311 schema with the Yelp schema.
- Output: `inventory.csv`, `schema_311_columns.csv`, `schema_311_vs_yelp.csv`.

## 2. Cleaning and enrichment (`pipeline/cleaning`, `pipeline/enrichment`)

| Table | Steps |
|---|---|
| 311 requests | column names → exact copies → types → complaint types → location → same issue, place and day → missing values → non-complaints removed |
| Yelp businesses | column names → Philadelphia scope (PA, ZIP 191xx) → location → removal of points over 1 km from every 311 point → duplicate listings → missing values |
| Yelp reviews | in-scope selection (chunks of 100,000) → column names → exact copies → link to kept listings → dates → missing values → reviews of removed businesses dropped |

Enrichment:
- Complaint phrases: counts of each normalized complaint type.
- Review keywords: up to 10 TF-IDF terms per business (tokens, stopwords, Porter stemming).
- Categories: string matching of labels, then broad groups derived from the data.

Major cleaning, enrichment and integration steps log row and column counts before and after (`step_counts.csv`).

Output: cleaned tables, keywords and enriched businesses (Parquet); cleaning reports (CSV).

## 3. Integration (`pipeline/integration`)

| Method | Rule |
|---|---|
| Geospatial | every business within 200 m (BallTree, haversine) |
| Feature-based | each complaint type matched to its best positive-scoring category labels, ties kept (TF-IDF, cosine similarity) |
| Hybrid | businesses within 200 m with positive category similarity, ranked by similarity (high to low), then distance, then business ID |

Output: geospatial and hybrid links, type-to-category mapping, integrated complaints (Parquet); radius evidence
and matched complaints per method (CSV).

## 4. Analysis (`pipeline/analysis`)

- ZIP analyses use the ZIP codes present in both cleaned datasets; the density and category analyses use all
  cleaned data.
- Complaint hotspots by ZIP code: top-10 bar chart and hexbin map.
- Business count vs complaint count by ZIP: Spearman correlation.
- Business density vs complaint frequency in 400 m hexagonal cells (cells with a complaint or business): Spearman
  correlation.
- Complaint-type shares near each business category group (geospatial links): heatmap.
- Output: 4 CSV tables, 5 PNG figures.

## Modules

| Package | Modules |
|---|---|
| common | `common` (files, names, counts, timing), `geo` (distances, hexagon grid), `text` (tokens, stemming) |
| acquisition | `acquisition` |
| cleaning | `scope`, `complaint_types`, `location`, `dedup`, `missing_values`, `time_coverage` |
| enrichment | `complaint_phrases`, `review_keywords`, `categories` |
| integration | `strategy_a`, `radius_evidence`, `strategy_b`, `strategy_c`, `comparison` |
| analysis | `zip_hotspots`, `zip_correlation`, `cell_density`, `group_type_shares`, `plots` |

## Files

| Folder | Content |
|---|---|
| `pipeline/*/` (config) | `column_names.csv`, `complaint_labels.csv`, `missing_value_rules.csv`, `heatmap_complaint_types.csv` |
| `data/processed/` | 8 Parquet files: cleaned tables, keywords, enriched businesses, match links, integrated complaints |
| `results/tables/` | 16 CSV tables, including `runtime.csv` (time and sampled peak memory per stage); generated locally, not committed |
| `results/plots/` | 5 PNG figures; generated locally, not committed |

## Run

- `python run.py`: full run (all phases; writes `runtime.csv`).
- `python run.py --from N`: rerun phase N (2, 3 or 4) and later phases; phase 2 reads the raw files, phases 3–4
  the saved outputs; `runtime.csv` is kept.

Coding conventions: see `CONTRIBUTING.md`.
