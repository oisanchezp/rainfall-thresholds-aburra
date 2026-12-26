"""
mc_set_a.py — Paquete A: MISMA slope unit, DISTINTA fecha.
==========================================================

Diseño caso-control apareado por slope unit. Para cada evento se
muestrean RATIO_NO_SI fechas de no-deslizamiento EN LA MISMA slope
unit, con estas reglas:

    1. Buffer temporal: la fecha no puede caer a ±EXCL_DAYS (15) días de
       NINGUNA fecha con deslizamiento del inventario (EXCL_SCOPE =
       "global"; incluye eventos descartados por el filtro húmedo y los
       del hold-out). Así la ausencia no comparte tormenta con ningún
       deslizamiento conocido y su lluvia no es casi idéntica a la de un
       evento (ver mc_common, DECISIONES 5).
    2. Separación mínima: las fechas de una misma slope unit (eventos y
       ausencias) quedan separadas más de MIN_SEP_DAYS (15) días.
    3. La fecha debe ser húmeda: 1d > 10 mm y 30d > 50 mm en el
       pluviómetro más cercano a la slope unit (el mismo criterio del
       inventario -> las dos clases quedan condicionadas igual).
    4. La fecha se sortea al azar en todo el registro anterior al
       hold-out (MATCH_TIME = None): puede caer en otro día, mes o año,
       y con otra fase ENSO.

VARIABLES DEL MODELO: solo las dinámicas (T = 1 d, P = 30 d anteriores,
ENSO). Las estáticas son idénticas en ambas clases por construcción
(misma slope unit), no discriminan y NO deben entrar ni interpretarse aquí.

USO:  python mc_set_a.py         (Monte Carlo con hold-out 80/20)
      python mc_set_a.py --cv    (validación cruzada; esquemas en CFG['CV_SCHEMES'])
SALIDAS (en CFG['OUT_DIR']): set_A_mc_*.csv, set_A_cv_*.csv, set_A.log
"""

import logging
import sys

import numpy as np
import pandas as pd

from mc_common import (CFG, CandidateSampler, add_T_P, add_rain,
                       apply_wet_filter, build_gauge_cache,
                       build_temporal_exclusion, group_events_by_su,
                       load_slope_units, merge_oni, nearest_gauge,
                       read_pluvios_gdf, run_crossval, run_montecarlo,
                       sample_same_su_absences, setup_logging, wet_candidates)

TAG = "set_A"

# --------------------------------------------------------------------
# Preparación (una sola vez, fuera del bucle Monte Carlo)
# --------------------------------------------------------------------
setup_logging(CFG["OUT_DIR"], TAG)

su = load_slope_units()
su_si = su[su[CFG["COL_TARGET"]] == 1].copy().reset_index(drop=True)

# Pluviómetro más cercano a cada slope unit con evento
gpl = read_pluvios_gdf(su.crs)
cache = build_gauge_cache(gpl["Codigo"].tolist())
su_si = nearest_gauge(su_si, gpl, set(cache.keys()))
su_si = su_si.dropna(subset=["Codigo_pluvio"]).copy()
su_si["Codigo_pluvio"] = su_si["Codigo_pluvio"].astype(int)
logging.info("Distancia SU-pluvio (m): mediana=%.0f | max=%.0f",
             su_si["dist_pluv_m"].median(), su_si["dist_pluv_m"].max())

# Lluvia de los eventos + filtro húmedo simétrico
su_si = add_rain(su_si, cache)
su_si = apply_wet_filter(su_si, "eventos")
su_si = merge_oni(su_si)
su_si["si_no"] = 1
logging.info("Eventos tras filtros: %d", len(su_si))

# Reglas 1 y 3: fechas húmedas candidatas sin el buffer temporal
excl = build_temporal_exclusion(CFG["EXCL_SCOPE"], CFG["EXCL_DAYS"], gpl, cache)
cand = wet_candidates(cache, excluded_dates=excl["global"],
                      excluded_by_gauge=excl["by_gauge"])

# Reglas 2 y 4: sorteo con separación mínima por slope unit
sampler = CandidateSampler(cand, match=CFG["MATCH_TIME"],
                           presence_times=su_si[CFG["COL_FECHA"]])
grupos = group_events_by_su(su_si)
logging.info("Slope units con evento: %d | eventos: %d", len(grupos), len(su_si))


# --------------------------------------------------------------------
# Dataset de una corrida Monte Carlo
# --------------------------------------------------------------------
def build_dataset(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df_no = sample_same_su_absences(grupos, sampler, rng, excl)
    df_no = add_rain(df_no, cache)                    # lluvia de SU fecha nueva
    df_no = apply_wet_filter(df_no, "ausencias")      # defensivo (ya cumplen)
    df_no = merge_oni(df_no)

    df = pd.concat([su_si.drop(columns="geometry", errors="ignore"), df_no],
                   ignore_index=True)
    return add_T_P(df)


# --------------------------------------------------------------------
# Monte Carlo o validación cruzada: solo variables dinámicas
# --------------------------------------------------------------------
if __name__ == "__main__":
    NUM, CAT = ["T", "P"], ["ENSO"]
    if "--cv" in sys.argv[1:]:
        run_crossval(TAG, build_dataset, NUM, CAT, su_all=su)
    else:
        run_montecarlo(TAG, build_dataset, num_cols=NUM, cat_cols=CAT)
