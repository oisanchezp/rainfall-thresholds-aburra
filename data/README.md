# Input data

This folder holds only public data: the daily table of the Oceanic Niño Index and the two Natural Earth layers of the location map. The rainfall and landslide data of the study belong to third parties and are not distributed here.

## Where to request the data

| Data | Owner | Contact |
|---|---|---|
| Hourly rain-gauge records and gauge metadata | SIATA, Sistema de Alerta Temprana de Medellín y el Valle de Aburrá (Área Metropolitana del Valle de Aburrá) | https://siata.gov.co |
| Landslide reports of the emergency line of Medellín | DAGRD, Departamento Administrativo de Gestión del Riesgo de Desastres de Medellín | https://www.medellin.gov.co/es/dagrd/ |
| Catalog of landslides with damage | GEOHAZARDS research group, Universidad Nacional de Colombia, Medellín | https://geohazards.com.co |
| Land cover map | SIATA | https://geoportal.siata.gov.co |
| Soil map (1:10,000) | DAGRAN, Departamento Administrativo de Gestión del Riesgo de Desastres de Antioquia | request to the institution |
| Oceanic Niño Index (ONI) | NOAA Climate Prediction Center | public; included here |

## Files that the code expects

Place the files in this folder with these names, or give other paths in a configuration file (see the main README).

| File | Used by | Content |
|---|---|---|
| `slope_units_final_mm.gpkg` (layer `slope_units_final_mm`) | `asociar_eventos_a_su_capitulo5.ipynb`, `static_variables.ipynb` | Slope units of the valley, without those with a mean slope of 10° or less. Columns: `su_id`, `slope_mean` (degrees), `curva_mean` (1/m), `cobertura` (land cover class), `suelos` (soil type), `zona_lluvia` (rainfall zone, used in the cross-validation), `acos_mean` and `asin_mean` (mean cosine and sine of the aspect, used for the relief of the location map) |
| `inventario_unificado.csv` | `asociar_eventos_a_su_capitulo5.ipynb` | Landslide inventory, one row per record. Columns: `fecha_hora_evento` (date and time), `latitud`, `longitud` (WGS 84), and, when available, `municipio`, `tipo_movimiento_masa`, `incertidumbre_fecha`, `incertidumbre_ubicacion` |
| `su_todas_con_inventario.gpkg` (layer `slope_units_cap5`) | all the models | Written by `asociar_eventos_a_su_capitulo5.ipynb`: the slope units, repeated once per landslide record, with `mm_si` (1 or 0) and `fecha_hora_evento` |
| `pluviometros_metadatos_20250506.csv` | all the models | One row per rain gauge. Columns: `Codigo`, `Longitude`, `Latitude` (WGS 84), `FechaInstalacion` |
| `pluvios_horarios/H_Datos_Procesados_Est_<Codigo>.csv` | all the models | Hourly series of each gauge. Columns: `Fecha` (date and time), `P` (rainfall of the hour, mm). Gaps are left as missing hours or missing values, not as zeros |
| `oni_diario_2010_2025.csv` | all the models | Included. Monthly ONI of the NOAA Climate Prediction Center repeated for every day of the month, from 2010 to 2025. Columns: `date`, `Year`, `Month`, `ONI`, `ENSO` (`El Niño`, `La Niña` or `Neutro`) |
| `eventos/eventos_altavista_20250428.csv`, `eventos/eventos_olivares_20250505.csv` | `mapas_evento_cap5.py`, `validacion_eventos_cap5.py` | Landslides of the two events of 2025. Columns: `fecha_hora`, `lon`, `lat` (WGS 84) |
| `amva.geojson` | `static_variables.ipynb`, `fig01_study_area.py` | Boundary of the metropolitan area |
| `Valle_Aburra_Def_con_id.shp` | `mapas_evento_cap5.py` | Municipal boundaries of the valley |
| `rio_aburra.gpkg` | `mapas_evento_cap5.py`, `fig01_study_area.py` | Aburrá (Medellín) River |
| `natural_earth/ne_10m_countries_nw_south_america.gpkg`, `natural_earth/ne_10m_admin1_colombia.gpkg` | `fig01_study_area.py` | Included. Countries of north-western South America and departments of Colombia, from Natural Earth (public domain, 1:10m) |

## Rules that the code applies to the rainfall series

- Repeated hours are collapsed with the maximum value.
- A gap is not rain of zero. Every rainfall total needs data in at least 90 % of the hours of its window; otherwise the observation is discarded or, in the maps, the slope unit is not evaluated.
- Each slope unit takes the rainfall of its nearest gauge.
- All the windows end at the hour of the observation.

The header of `code/mc_common.py` documents these and the other decisions.
