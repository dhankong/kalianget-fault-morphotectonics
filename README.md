# Kalianget Fault morphotectonics: scripts, data and results

Supporting material for: *A Multi-Evidence Test of a Sinistral Restraining Step: Swath Profiles, Channel Steepness, Block Rotation and Fracture Analysis at the Kalianget Fault, Central Java, Indonesia* (Comptes Rendus. Geoscience, submitted; article DOI: to be added). Release `v1.0-submission` accompanies the submitted manuscript.

The folders follow the order of the analyses in the article (Sections 4.1 to 4.4, Figures 8 and 9).

## Layout

| Folder | Content |
|---|---|
| `scripts/` | Python scripts (table below) |
| `data/fracture/` | Fracture-trace tables (123 traces) and the trace-to-stream azimuth table |
| `data/interpretation/` | Our own interpretation layers: swath rectangle and axis, west and east fault-zone polygons, pop-up polygon, fracture traces, reservoir outline, rotated and reference blocks with their crest lines |
| `results/` | Numerical outputs behind the numbers, tables and figures of the article, by section |
| `figures/` | Figures 8 and 9 as printed in the article |

## Scripts by article section

| Section | Script | Role |
|---|---|---|
| 4.1 Swath profiles | `01_swath.py` | Swath axis, profiles and metrics with our own routines (used for the cross-check) |
| | `10_swath_topotoolbox.py` | Swath profiles with the TopoToolbox functions `compute_swath_distance_map` and `transverse_swath`, width sensitivity (Figure S2) |
| | `23_swath_fault_zone_crosscheck.py` | Minima per 500 m sub-swath and position of the trough relative to the fault-zone polygons (Table S1) |
| 4.2 Channel steepness | `02_ksn.py` | Channel network, formation-normalised statistics, 2 x 2 km cell bootstrap (seed 42) |
| | `14b_ksn_pointwise500_mean.py` | ksn averaged over 500 m reaches; **source of the East/West ratio of the article** |
| | `11_ksn_topotoolbox.py`, `12_ksn_tt_matched.py` | Window (z-chi) estimator and comparison of estimators (Figure S3) |
| | `14_ksn_pointwise500.py` | Median-over-reach variant, discarded (Text S1) |
| | `13_figs_topotoolbox.py` | Figures of Sections 4.1 and 4.2 |
| 4.3 Rotated block | `03_rotated_block.py` | 100 m crest chords of RB and UB, morphometry, window-based null model (Figure S1) |
| | `03b_rb_simple.py` | Segment means of the crests and Welch interval (the numbers of Section 4.3) |
| 4.4 Fracture traces | `19_fracture_statistics.py` | All statistics of Section 4.4, Table I and Table S2 (seed 42) |
| | `river_bias_test.py` | Azimuth of the nearest stream per trace |
| Figures 8 and 9 | `32_fracture_figures.py` | Rose diagrams, stream-alignment check and synthesis |
| all | `verify_numbers.py` | Recomputes 49 numbers of the article (layer geometry, block areas, null-model fractions, swath metrics, ksn counts, rotated-block interval) from the files of this repository and compares them with the article |
| helpers | `common.py`, `figstyle.py`, `setup_inputs.py` | Shared functions, plotting style, input folder builder |

## Setup

Python 3.12 with TopoToolbox for Python 0.0.12, NumPy, SciPy, pandas, GeoPandas, rasterio, statsmodels and Matplotlib.

Scripts of Sections 4.1 to 4.3 read their inputs from a folder `00_input/<layer>/<layer>.shp` next to `scripts/`. Run `python scripts/setup_inputs.py <path to DEM>` to build it from `data/interpretation/`.

## Reproducing the numbers of the article

1. **Fracture statistics (Table S2).** Put the three CSV files of `data/fracture/` and the layers `01_formasi_geologi.shp`, `02_sesar_peta_geologi.shp` (digitised from the geological sheets, not included) and `05_zona_sesar_interpretasi.shp` in one folder, then `python scripts/19_fracture_statistics.py <folder>`. The output has 56 quantities and is identical to `results/4.4_fracture/fracture_statistics_results.csv`.
2. **Figures 8 and 9.** `python scripts/32_fracture_figures.py data/fracture`.
3. **Rotated block (Section 4.3).** Copy `crest_chords_100m.csv` and `simple_shear_rotation_test.csv` from `results/4.3_rotated_block/` to `outputs/03_rotated_block/`, then `python scripts/03b_rb_simple.py`. The output table `crest_segments_500m.csv` is identical to the one in `results/4.3_rotated_block/` (RB N42.5E, UB N71.9E, difference -29.4 degrees, 95% Welch interval -43.8 to -15.0 degrees). The script also writes a comparison of the crest angles with Y that is not used in the article. To recompute the chords from the crest lines, run `03_rotated_block.py` (needs the DEM and the fault layers below).
4. **Numbers of the article.** `python scripts/verify_numbers.py` (needs numpy, pandas, scipy, geopandas) recomputes the numbers that are not written by one analysis script and prints recomputed against printed value.
5. **Swath and ksn (Sections 4.1 and 4.2).** Run the scripts in the order of the table with the DEM in `00_input`. The stored outputs are in `results/4.1_swath/` (including the mean profiles of the three segments) and `results/4.2_ksn/` (including the 7,919 nodes of the near-fault domain and the independent NumPy estimator of `02_ksn.py`); `Table_S1_subswath_trough_as_printed.csv` reproduces Table S1 of the Supplementary material.

## What is not redistributed

* The DEMNAS 8 m elevation model (Indonesian Geospatial Information Agency, BIG; www.tanahair.indonesia.go.id), to be reprojected to UTM zone 49S (EPSG:32749) and saved as `00_input/DEMNAS_8m_UTM49S_Wadaslintang.tif`.
* The layers digitised from the geological sheets of Asikin et al. (1992) and Condon et al. (1996): formations, sheet faults and the strike-slip lines used by `03_rotated_block.py` and `19_fracture_statistics.py`. Digitise them from the cited sheets.
* The ksn analysis boundary (`batas_sekitar_sesar`, the near-fault domain polygon of `02_ksn.py`) and the intermediate ksn network `ksn_v3.gpkg` are regenerated by `02_ksn.py` from the DEM.

## Conventions

All coordinates are in EPSG:32749 (UTM 49S) unless stated; the block and fault-zone shapefiles are in EPSG:4326 and are reprojected by `common.py`. Azimuths are in degrees clockwise from north. In the article every direction is written N0 to 180 degrees E; script 19 writes azimuths west of north as N...W (N62.3W is N117.7E in the article).

## Licence

Code: MIT (see `LICENSE`). Data and results: CC BY 4.0.
