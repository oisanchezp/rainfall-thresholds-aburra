"""
mc_set_c.py — Paquete C: DISTINTA slope unit y DISTINTA fecha.
==============================================================

Diseño caso-control NO apareado (el de Steger et al. 2024 y Moreno et
al. 2024). Es el único paquete donde estáticas y dinámicas se estiman
juntas, y el que sostiene el modelo final y los umbrales.

Reglas para las ausencias:
    1. Buffer espacial: slope unit a más de MIN_DIST_M (200 m) de
       cualquier slope unit con evento.
    2. Buffer temporal: la fecha no puede caer a ±EXCL_DAYS (15) días de
       NINGUNA fecha con deslizamiento del inventario (EXCL_SCOPE =
       "global"; incluye eventos descartados por el filtro húmedo y los
       del hold-out). Así la ausencia no comparte tormenta con ningún
       deslizamiento conocido y su lluvia no es casi idéntica a la de un
       evento (ver mc_common, DECISIONES 5).
    3. Filtro húmedo en el sitio y la fecha de la ausencia:
       1d > 10 mm y 30d > 50 mm.
    4. La fecha se sortea al azar en todo el registro anterior al
       hold-out (MATCH_TIME = None): puede caer en otro día, mes o año,
       y con otra fase ENSO.

------------------------------------------------------------------
LO QUE HAY QUE VIGILAR CON LAS REGLAS 2 Y 4
------------------------------------------------------------------
El inventario se concentra en las temporadas de lluvia de 2021-2024.
Un buffer global de ±15 días veta buena parte de esas temporadas, así
que las ausencias caerán sobre todo en otros años y en meses más secos.
El modelo puede entonces separar las clases por ÉPOCA (año, mes, fase
ENSO, lluvia antecedente estacional) y no solo por proceso. El script
deja la evidencia para decidir:
    - buffer_temporal_por_anio.csv : fracción del calendario vetada
    - set_C_mc_composicion.csv     : conteos por clase y año, mes y ENSO
    - set_C --cv (month; year si se
      agrega a CV_SCHEMES)         : desempeño por mes y por año apartado
Sensibilidad recomendada (sin tocar este archivo, vía MC_CFG_OVERRIDE):
    {"EXCL_SCOPE": "gauge", "MATCH_TIME": "year_month"}
    -> buffer de ±15 días solo alrededor de los deslizamientos del mismo
       pluviómetro, y ausencias con la distribución año-mes de las
       presencias, como en Steger et al. (2024).

Versiones anteriores: EXCL_DAYS_C = 0 (solo el día del evento) con
emparejamiento año-mes. Con MATCH_TIME = False el sorteo seguía limitado
a los meses con eventos; ese error quedó corregido (None = todo el
registro).

USO:  python mc_set_c.py         (Monte Carlo con hold-out 80/20)
      python mc_set_c.py --cv    (validación cruzada; esquemas en CFG['CV_SCHEMES'])
"""

import logging
import sys

import numpy as np
import pandas as pd

from mc_common import (CFG, CandidateSampler, add_T_P, add_rain,
                       apply_wet_filter, build_gauge_cache,
                       build_temporal_exclusion, load_slope_units, merge_oni,
                       nearest_gauge, read_pluvios_gdf, run_crossval,
                       run_montecarlo, setup_logging, wet_candidates)

TAG = "set_C"

# Holgura de sorteo: algunas ausencias se pierden por cobertura de datos
# en la ventana de 31 días; se sortea un poco más y se recorta a 2:1.
EXTRA = 1.15

# --------------------------------------------------------------------
# Preparación (una sola vez)
# --------------------------------------------------------------------
setup_logging(CFG["OUT_DIR"], TAG)

su = load_slope_units()
su_si = su[su[CFG["COL_TARGET"]] == 1].copy().reset_index(drop=True)
su_no = su[su[CFG["COL_TARGET"]] == 0].copy()

# Regla 1: buffer espacial de 200 m
geom_si = su_si.geometry.buffer(CFG["MIN_DIST_M"])
buffer_union = (geom_si.union_all() if hasattr(geom_si, "union_all")
                else geom_si.unary_union)
elegibles = (su_no[~su_no.geometry.intersects(buffer_union)]
             .copy().reset_index(drop=True))
logging.info("SU ausencia elegibles (>%.0f m de un evento): %d de %d",
             CFG["MIN_DIST_M"], len(elegibles), len(su_no))

# Pluviómetros
gpl = read_pluvios_gdf(su.crs)
cache = build_gauge_cache(gpl["Codigo"].tolist())

su_si = nearest_gauge(su_si, gpl, set(cache.keys()))
su_si = su_si.dropna(subset=["Codigo_pluvio"]).copy()
su_si["Codigo_pluvio"] = su_si["Codigo_pluvio"].astype(int)

elegibles = nearest_gauge(elegibles, gpl, set(cache.keys()))
elegibles = elegibles.dropna(subset=["Codigo_pluvio"]).copy()
elegibles["Codigo_pluvio"] = elegibles["Codigo_pluvio"].astype(int)
logging.info("Distancia SU-pluvio ausencias (m): mediana=%.0f | max=%.0f",
             elegibles["dist_pluv_m"].median(), elegibles["dist_pluv_m"].max())

# Lluvia y filtro húmedo de los eventos
su_si = add_rain(su_si, cache)
su_si = apply_wet_filter(su_si, "eventos")
su_si = merge_oni(su_si)
su_si["si_no"] = 1
su_si[CFG["COL_FECHA"]] = pd.to_datetime(su_si[CFG["COL_FECHA"]])
logging.info("Eventos tras filtros: %d", len(su_si))

if CFG["EXCL_SCOPE"] == "su":
    raise ValueError("En el paquete C las ausencias nunca tuvieron evento: "
                     "usa EXCL_SCOPE='global' o 'gauge'.")

# Reglas 2 y 3: fechas húmedas sin el buffer temporal
excl = build_temporal_exclusion(CFG["EXCL_SCOPE"], CFG["EXCL_DAYS"], gpl, cache)
cand = wet_candidates(cache, excluded_dates=excl["global"],
                      excluded_by_gauge=excl["by_gauge"])

# Regla 4: sorteo aleatorio (o emparejado, si MATCH_TIME lo pide)
sampler = CandidateSampler(cand, match=CFG["MATCH_TIME"],
                           presence_times=su_si[CFG["COL_FECHA"]])

n_no_target = CFG["RATIO_NO_SI"] * len(su_si)

# Pool de slope units cuyo pluviómetro tiene candidatas utilizables
pool_base = elegibles[elegibles["Codigo_pluvio"].isin(cand.keys())]
logging.info("Pool de SU ausencia utilizable: %d (se necesitan %d)",
             len(pool_base), n_no_target)
if len(pool_base) < n_no_target:
    raise ValueError(
        f"Pool insuficiente: {len(pool_base)} < {n_no_target}. "
        "Revisa el filtro humedo, el buffer temporal o la cobertura de las series.")


# --------------------------------------------------------------------
# Dataset de una corrida Monte Carlo
# --------------------------------------------------------------------
def build_dataset(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sampler.n_fallback = 0

    n_draw = min(len(pool_base), int(np.ceil(EXTRA * n_no_target)))
    pick = rng.choice(pool_base.index.values, size=n_draw, replace=False)
    filas = []
    sin_fecha = 0

    for i in pick:
        row = pool_base.loc[i]
        t = sampler.pick(int(row["Codigo_pluvio"]), 1, rng)
        if not t:
            sin_fecha += 1
            continue
        fila = row.drop(labels=["geometry"], errors="ignore").to_dict()
        fila[CFG["COL_FECHA"]] = t[0]
        fila["si_no"] = 0
        filas.append(fila)

    if sin_fecha:
        logging.warning("  %d SU descartadas por no tener fecha candidata",
                        sin_fecha)
    if not filas:
        raise ValueError(
            "No se genero ninguna ausencia en el paquete C. Revisa en el log "
            "'Pool de SU ausencia utilizable' y 'horas candidatas'.")

    df_no = pd.DataFrame(filas)
    df_no = add_rain(df_no, cache)
    df_no = apply_wet_filter(df_no, "ausencias")   # defensivo
    df_no = merge_oni(df_no)
    k = CFG["LTR_DAYS"] + 1
    df_no = df_no.dropna(subset=["1d", f"{k}d", "ENSO"]).head(n_no_target)
    if len(df_no) < n_no_target:
        logging.warning("  ausencias válidas: %d de %d", len(df_no), n_no_target)

    df = pd.concat([su_si.drop(columns="geometry", errors="ignore"), df_no],
                   ignore_index=True)
    df = add_T_P(df)
    if sampler.n_fallback:
        logging.info("  sorteos sin periodo emparejado disponible: %d",
                     sampler.n_fallback)
    logging.info("  dataset: SI=%d | NO=%d | total=%d",
                 int((df.si_no == 1).sum()), int((df.si_no == 0).sum()), len(df))
    return df


# --------------------------------------------------------------------
# Monte Carlo o validación cruzada: estáticas + dinámicas (modelo completo)
# --------------------------------------------------------------------
if __name__ == "__main__":
    NUM = ["T", "P", "slope_mean", "curva_mean"]
    CAT = ["cobertura", "suelos", "ENSO"]
    if "--cv" in sys.argv[1:]:
        run_crossval(TAG, build_dataset, NUM, CAT, su_all=su)
    else:
        run_montecarlo(TAG, build_dataset, num_cols=NUM, cat_cols=CAT)
