# Rainfall thresholds for landslides in the Aburrá Valley: code and results

Code, tables of results and figures of the article

> Sanchez, O. and Aristizábal, E.: Spatial dynamic rainfall thresholds for landslide in the Aburrá Valley, Colombia, EGUsphere [preprint], https://doi.org/10.5194/egusphere-2026-6736, 2026.

The article was submitted to *Natural Hazards and Earth System Sciences*. It derives rainfall thresholds for each slope unit of the Aburrá Valley from landslide records, terrain, rainfall and the phase of the El Niño-Southern Oscillation. It compares three sampling designs of the non-landslide observations and three models (logistic regression, generalized additive model and random forest) over 100 Monte Carlo runs per design.

## What is in this repository

| Folder | Content |
|---|---|
| `code/` | Python scripts and Jupyter notebooks of the whole workflow |
| `results/montecarlo/` | Tables of the Monte Carlo runs, of the cross-validation and of the search of the rainfall windows, and the fitted additive model of the representative run |
| `results/maps/` | Tables of the check of the dynamic maps with the two events of 2025 |
| `results/tables/` | Counts of the inventory and of the static predictors |
| `figures/` | Figures of the article |
| `data/` | Description of the input data, and the two public inputs: the daily table of the Oceanic Niño Index and the Natural Earth layers of the location map |

## What is not in this repository

The rainfall records and the landslide records are not included. The rain-gauge records belong to SIATA (Sistema de Alerta Temprana de Medellín y el Valle de Aburrá). The landslide records from which the inventory was built belong to the DAGRD (Departamento Administrativo de Gestión del Riesgo de Desastres de Medellín) and to the GEOHAZARDS research group of the Universidad Nacional de Colombia. They must be requested from these institutions.

For the same reason, the files that hold individual observations are not included: the slope-unit layer with the inventory, the observations sampled in each run, the records set aside after 1 April 2025, and the tables by slope unit and by landslide of the two events. The scripts write them when they are run with the data.

[`data/README.md`](data/README.md) describes every input file, so that the workflow can be run by anyone who obtains the data.

## Workflow

Run everything from the `code/` folder, in this order.

| Step | Script or notebook | What it does | Main outputs |
|---|---|---|---|
| 1 | `asociar_eventos_a_su_capitulo5.ipynb` | Assigns each landslide record to its slope unit | `data/su_todas_con_inventario.gpkg`, `results/tables/cap5_flujo_inventario.csv` |
| 2 | `fig01_study_area.py`, `static_variables.ipynb` | Map of the study area and maps of the static predictors | `figures/valle_aburra.png`, `figures/fig_static_variables.png` |
| 3 | `mc_window_search.py`, `plot_window_search.ipynb` | Search of the short-term and long-term rainfall windows with training set A | `window_search_*.csv`, `figures/fig_window_search.png` |
| 4 | `mc_set_a.py`, `mc_set_b.py`, `mc_set_c.py` | 100 Monte Carlo runs of each training set with the three models | `set_X_mc_*.csv` |
| 5 | `mc_set_a.py --cv`, `mc_set_b.py --cv`, `mc_set_c.py --cv` | Cross-validation by month, soil type, land cover class and rainfall zone | `set_X_cv_*.csv` |
| 6 | `plot_model_performance.ipynb`, `plot_cv.ipynb` | Performance and cross-validation tables and figures | `performance_*.csv`, `cv_*.csv`, `figures/fig_performance_*.png`, `figures/fig_cv_*.png` |
| 7 | `plot_importancia_effects.ipynb` | Permutation importance, SHAP values, partial effects and odds ratios | `figures/fig_importance.png`, `fig_shap_*.png`, `fig_gam_effects_*.png`, `fig_lr_odds_C.png` |
| 8 | `plot_thresholds.ipynb` | Probability cut-offs, rainfall thresholds and model of the representative run | `set_C_cutoffs_summary.csv`, `set_C_thresholds_mm.csv`, `gam_set_C_star.joblib`, `figures/fig_roc_cutoffs_C.png`, `figures/fig_tp_thresholds_C.png` |
| 9 | `mapas_evento_cap5.py altavista`, `mapas_evento_cap5.py olivares` | Hourly maps of rainfall and alert level for the two events | `results/maps/fig_event_*.png` (copied to `figures/`) |
| 10 | `validacion_eventos_cap5.py` | Check of the maps against the landslides of the two events | `results/maps/validacion_eventos_*.csv` |
| 11 | `check_muestras_RC2.py`, `check_cortes_filtro_RC2.py` | Descriptive figures quoted in the article: rainfall of each class, cut-offs across runs, records left out by the rainfall filter | text summaries |

`mc_common.py` holds everything the three training sets share: loading of the slope units and of the gauge series, rainfall accumulations with a control of data coverage, the rainfall filter, the sampling rules, the three models, the metrics and the Monte Carlo and cross-validation loops. Its header documents each decision.

The three training sets differ in how the non-landslide observations are drawn:

- **A** (`mc_set_a.py`): same slope unit as a landslide, another date. Only the rainfall and the ENSO phase enter the models.
- **B** (`mc_set_b.py`): same date as a landslide, another slope unit.
- **C** (`mc_set_c.py`): another date and another slope unit. The thresholds come from this set.

## Tables of results

All the tables are in `results/`. In the file names, `X` is the training set (A, B or C).

| File | Content |
|---|---|
| `set_X_mc_metrics.csv` | One row per run and model (LR, GAM, RF): size of the data set (`n`, `n_si` landslides, `n_no` non-landslide observations), AUROC (`auc`), average precision (`ap`), Brier score, and F1, balanced accuracy, recall, precision, false positive rate (`pofd`) and Hanssen-Kuipers score (`hk`) at a cut-off of 0.5, with the counts `tp`, `tn`, `fp`, `fn` of the test part |
| `set_X_mc_thresholds.csv` | Probability cut-offs of each run: first cut-off that reaches a true positive rate of 95, 85 and 70 % (`P_TPR95`, `P_TPR85`, `P_TPR70`) and Youden-optimal cut-off (`P_OPT`), with their `tpr`, `fpr` and `tnr` |
| `set_X_mc_importance.csv` | Permutation importance of each predictor (loss of AUROC), per run and model |
| `set_X_mc_roc.csv` | ROC curve of each run and model on a common grid of false positive rates |
| `set_X_mc_composicion.csv` | Number of observations of each class by year, month and ENSO phase, per run |
| `set_X_mc_fallidas.csv` | Runs that failed (none) |
| `set_X_cv_folds.csv`, `set_X_cv_pooled.csv`, `set_X_cv_bloques.csv` | Cross-validation: scores by fold, scores of the pooled out-of-fold predictions, and number of slope units in each block |
| `cv_tabla_auroc.csv`, `cv_tabla_delta.csv`, `cv_folds_resumen.csv` | Cross-validation tables of the article |
| `performance_table.csv`, `performance_table_full.csv`, `performance_paired.csv` | Performance tables of the article and paired differences between models |
| `window_search_raw.csv`, `window_search_summary.csv`, `window_search_top10.csv` | AUROC of every combination of rainfall windows, per run and summarized |
| `set_C_cutoffs_summary.csv` | Median cut-offs of training set C with their median true positive, false positive and true negative rates |
| `set_C_thresholds_mm.csv` | Daily rainfall needed to reach each cut-off, by land cover class, ENSO phase and antecedent rainfall |
| `buffer_temporal_por_anio.csv` | Share of the days of each year excluded by the margin of 15 days around the dates with landslides |
| `gam_set_C_star.joblib` | Fitted additive model of the representative run of set C (see the note below) |
| `maps/validacion_eventos_contingencia.csv`, `maps/validacion_eventos_niveles.csv` | Check with the Altavista and Olivares events: hits, misses, alerted slope units and lead times by alert level. The column `far` is the false positive rate of the table of the article: alerted slope units without landslides over all the evaluated slope units without landslides |
| `tables/cap5_flujo_inventario.csv` | Number of landslide records kept at each step of the assignment to slope units |
| `tables/static_variables_summary.csv` | Number and percentage of slope units in each class of the static predictors |

The false positive rates of these tables are shares of the sampled non-landslide observations of each test part, which hold two non-landslide observations per landslide. They are not frequencies of false alarms in continuous operation.

`gam_set_C_star.joblib` is a Python pickle. It loads with pygam 0.12.0 and needs `code/mc_common.py` on the Python path. Load pickle files only from sources you trust. The notebook `plot_thresholds.ipynb` rebuilds it from the data.

## Figures

| File | Figure | Made by |
|---|---|---|
| `valle_aburra.png` | Study area and landslide inventory | `fig01_study_area.py` |
| `fig_static_variables.png` | Static predictors by slope unit | `static_variables.ipynb` |
| `fig_window_search.png` | Search of the rainfall windows | `plot_window_search.ipynb` |
| `fig_performance_box.png`, `fig_performance_runs.png`, `fig_performance_paired.png` | Performance of the three models under the three training sets | `plot_model_performance.ipynb` |
| `fig_cv_auroc.png`, `fig_cv_detail_C.png` | Cross-validation | `plot_cv.ipynb` |
| `fig_importance.png` | Permutation importance | `plot_importancia_effects.ipynb` |
| `fig_gam_effects_C.png`, `fig_gam_effects_A.png` | Partial effects of the additive model | `plot_importancia_effects.ipynb` |
| `fig_shap_summary_C.png`, `fig_shap_dependence_C.png` | SHAP values of the random forest | `plot_importancia_effects.ipynb` |
| `fig_lr_odds_C.png` | Odds ratios of the logistic regression | `plot_importancia_effects.ipynb` |
| `fig_roc_cutoffs_C.png` | ROC curve and probability cut-offs | `plot_thresholds.ipynb` |
| `fig_tp_thresholds_C.png` | Rainfall thresholds for two land cover classes and two ENSO phases | `plot_thresholds.ipynb` |
| `fig_event_altavista_lluvia.png`, `fig_event_altavista_alerta.png` | Rainfall and alert level during the Altavista event (27 to 28 April 2025) | `mapas_evento_cap5.py` |
| `fig_event_olivares_lluvia.png`, `fig_event_olivares_alerta.png` | Rainfall and alert level during the Olivares event (4 to 5 May 2025) | `mapas_evento_cap5.py` |

The two diagrams of the article (definition of the rainfall windows and flowchart of the method) are not produced by this code and are not here. The hourly animations of the two events are at https://doi.org/10.5281/zenodo.22243857.

## Running the code

The results were reproduced with Python 3.14 and the package versions listed in `requirements.txt`.

```bash
pip install -r requirements.txt
cd code
python mc_set_c.py            # 100 Monte Carlo runs of training set C
python mc_set_c.py --cv       # cross-validation of training set C
```

The scripts look for the input files in `data/`, with the names given in `data/README.md`, and write to `results/`. To use other paths or to change a parameter without editing the code, copy `config.example.json`, edit it and point the environment variable `MC_CFG_OVERRIDE` to it:

```bash
MC_CFG_OVERRIDE=../config.local.json python mc_set_c.py
```

Any key of the dictionary `CFG` of `mc_common.py` can be set there, for example `{"N_MC": 10}` for a short test. Relative paths are resolved from the `code/` folder.

Running the code with the data writes files that hold individual observations (for example `results/montecarlo/set_C_mc_muestras.csv.gz` and `results/montecarlo/holdout_events.csv`). The `.gitignore` of this repository keeps them, and everything placed in `data/`, out of version control.

## Language

The article is in English. The code was written for a thesis in Spanish, so comments, log messages and several names are in Spanish. The most frequent ones:

| Spanish | English |
|---|---|
| paquete A, B, C | training set A, B, C |
| corrida | run |
| deslizamiento, evento | landslide, landslide record |
| ausencia | non-landslide observation |
| pluviómetro | rain gauge |
| lluvia | rainfall |
| cobertura | land cover |
| suelos | soil type |
| pendiente, curvatura | slope, curvature |
| corte, umbral | cut-off, threshold |
| `si_no`, `mm_si` | class: 1 landslide, 0 non-landslide |
| `T`, `P` | short-term rainfall (24 hours) and long-term rainfall (the 30 days before those 24 hours) |

## License

The code is released under the MIT License (see `LICENSE`). The figures and the tables of results are released under the Creative Commons Attribution 4.0 License (CC BY 4.0), the license of the article. The two layers in `data/natural_earth/` come from Natural Earth and are in the public domain, and the Oceanic Niño Index is public data of the NOAA Climate Prediction Center.

## How to cite

Please cite the article given at the top of this page. `CITATION.cff` has the reference of this repository.
