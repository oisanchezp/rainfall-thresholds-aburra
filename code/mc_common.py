"""
mc_common.py
============

Módulo común para los tres paquetes de entrenamiento (A, B, C), para el
barrido de ventanas de lluvia y para la validación cruzada. TODO lo que
comparten los paquetes vive aquí, de modo que una regla se corrige UNA vez
y aplica a los tres:

    - carga de slope units y del inventario            (load_slope_units)
    - carga de series de pluviómetros                  (load_gauge_series)
        * duplicados de fecha-hora colapsados con max()
        * huecos como NaN + contador de cobertura (NO fill con ceros)
    - acumulados de lluvia con control de cobertura    (rain_at, add_rain)
    - variables de lluvia del modelo T (STR) y P (LTR) (add_T_P)
    - filtro de días húmedos: 1d > 10 mm y 30d > 50 mm
    - buffer espacial de 200 m
    - buffer temporal de ±EXCL_DAYS alrededor de las fechas con
      deslizamiento                                    (build_temporal_exclusion)
    - separación mínima entre observaciones de una misma slope unit
    - sorteo de instantes húmedos para las ausencias   (CandidateSampler)
    - hold-out temporal desde HOLDOUT_START
    - asignación del pluviómetro más cercano           (nearest_gauge)
    - fusión con ONI/ENSO                              (merge_oni)
    - los tres modelos (LR, GAM, RF) con la MISMA interfaz
    - métricas, umbrales por TPR e importancia por permutación
    - el bucle Monte Carlo genérico                    (run_montecarlo)
    - la validación cruzada aleatoria, temporal y espacial (run_crossval)

Cada script de paquete (mc_set_a.py, mc_set_b.py, mc_set_c.py) solo
define CÓMO se construye su dataset y qué variables usa; el resto lo
hace este módulo.

USO DE LOS SCRIPTS
------------------
    python mc_set_c.py          -> Monte Carlo con hold-out 80/20 (como antes)
    python mc_set_c.py --cv     -> validación cruzada aleatoria, temporal y
                                   espacial (Steger et al., 2024)

Para cambiar rutas o parámetros sin editar este archivo, define la
variable de entorno MC_CFG_OVERRIDE con la ruta de un JSON, por ejemplo
{"N_MC": 10, "CV_N_RUNS": 5}. Sus claves reemplazan las de CFG.

Las rutas relativas (en CFG o en el JSON) se resuelven desde la carpeta
de los scripts (BASE_DIR), no desde la carpeta en la que se lanza python.
Al inicio, setup_logging() registra las rutas resueltas y se detiene con
un mensaje claro si falta alguna entrada.

DECISIONES DOCUMENTADAS
-----------------------
1. DUPLICADOS: las series traen horas repetidas por el solapamiento de
   rangos al concatenar actualizaciones. Se colapsan con
   groupby('Fecha')['P'].max(): la mayoría de duplicados son copias
   exactas y, en los pares discrepantes, uno suele ser 0 o un registro
   incompleto, de modo que max() preserva la lectura válida.
   NO usar sum(): duplica la lluvia.

2. HUECOS: un hueco de datos NO es lluvia cero. La serie se regulariza
   con asfreq('h') dejando NaN, y se lleva un contador acumulado de
   horas con dato (cv). Cada acumulado de k días exige una cobertura
   mínima (MIN_COV) dentro de su ventana; si no la cumple, devuelve NaN
   y la observación se descarta (y se cuenta cuántas se descartaron).

3. FILTRO DE DÍAS HÚMEDOS (exposición): se aplica el MISMO criterio a
   eventos y no-eventos (1d > UMBRAL_1D y 30d > UMBRAL_30D), de modo
   que ambas clases están condicionadas igual y el modelo compara
   condiciones lluviosas con y sin deslizamiento, no lluvia vs. sequía.

4. VARIABLES DE LLUVIA: todas las ventanas son móviles y terminan en la
   HORA de la observación (la hora reportada del deslizamiento o la hora
   sorteada de la ausencia).
       T = R(24 h)                          -> STR, 1 día
       P = R(LTR_DAYS + 1 días) - R(24 h)   -> LTR, los LTR_DAYS días
                                               anteriores a la ventana T
   Con LTR_DAYS = 30, P cubre exactamente 30 días, igual que la
   combinación (STR = 1 d, LTR = 30 d) del barrido de ventanas
   (mc_window_search.py). La versión anterior usaba R(30 d) - R(1 d),
   es decir, 29 días.

5. BUFFER TEMPORAL (paquetes A y C): ninguna ausencia puede caer a
   ±EXCL_DAYS (15) días de una fecha con deslizamiento. Con
   EXCL_SCOPE = "global" se usan TODAS las fechas del inventario
   (cualquier slope unit, incluidas las que el filtro húmedo descartó y
   las reservadas para el hold-out). Justificación:
     a) Evita pares casi idénticos con etiquetas opuestas. La lluvia de
        un mismo pluviómetro está autocorrelacionada de un día a otro.
        Con ±15 días la ventana de 24 h de una ausencia nunca coincide
        con la de un deslizamiento, y su ventana antecedente de 30 días
        comparte menos de la mitad de sus días con la de cualquier
        deslizamiento.
     b) Reduce las falsas ausencias. El inventario sale de reportes de
        daño y no registra todas las fallas de una tormenta; alejarse de
        las fechas con deslizamiento reduce la probabilidad de etiquetar
        como "sin deslizamiento" un día en que sí los hubo.
   Las ausencias pueden caer en otros días, meses o años, y con otra
   fase ENSO. Las funciones de diagnóstico registran cuánto calendario
   elimina el buffer y la composición temporal de cada clase.
   Alternativas para análisis de sensibilidad:
       EXCL_SCOPE = "gauge": solo las fechas con deslizamiento cuyo
                             pluviómetro más cercano es el mismo.
       EXCL_SCOPE = "su"   : solo las fechas de la misma slope unit
                             (versión anterior del paquete A).
       MATCH_TIME = "month" o "year_month": las ausencias imitan la
                             distribución mensual (o año-mes) de las
                             presencias, como en Steger et al. (2024).
       ABS_START  = "2021-01-01": las ausencias solo se sortean desde
                             esa fecha (periodo con inventario
                             sistemático; antes, una fecha "sin
                             deslizamiento" puede ser solo una fecha sin
                             reporte).
   El filtro húmedo NO neutraliza el efecto del buffer: es un piso
   (10 mm, 50 mm) muy por debajo de la lluvia típica de las presencias, y
   el buffer actúa dentro del conjunto ya filtrado.

6. SEPARACIÓN MÍNIMA: dos observaciones de una misma slope unit deben
   estar separadas más de MIN_SEP_DAYS días (por defecto igual a
   EXCL_DAYS), para no tratar como independientes medidas repetidas del
   mismo lugar.

7. RELACIÓN 2:1 y SPLIT 80/20 ESTRATIFICADO POR CLASE Y AGRUPADO POR
   SLOPE UNIT (StratifiedGroupKFold), iguales en los tres paquetes.

8. HOLD-OUT TEMPORAL: los deslizamientos ocurridos desde HOLDOUT_START
   (1 de abril de 2025) NO entran al entrenamiento ni al test, y las
   fechas candidatas de las ausencias tampoco cruzan esa fecha. La
   primera temporada de lluvias de 2025 queda así reservada como
   periodo de validación independiente para los mapas dinámicos.
   El corte se aplica en DOS sitios y los dos hacen falta:
       - load_slope_units() : filtra las presencias
       - wet_candidates()   : limita las fechas de las ausencias
   Los eventos apartados se guardan en holdout_events.csv.

9. CATEGORÍAS:
     - La regresión logística usa una clase de referencia por variable
       categórica (la más frecuente en el entrenamiento, o la fijada en
       LR_REF_LEVELS). Los odds ratios se leen "respecto a la referencia".
     - LR y GAM reemplazan una categoría que no apareció en el
       entrenamiento por la referencia o la moda. Sin esto, pyGAM lanza
       un error y la corrida completa se pierde.
     - En la validación cruzada (run_crossval) eso no basta: al dejar
       fuera una clase de cobertura o de suelo, TODO el pliegue de prueba
       tiene una clase que el modelo no vio, y cada modelo la trataría
       distinto (LR como la referencia, GAM como la moda, RF con todos
       los indicadores en cero). Ahí la clase no vista se marginaliza:
       se predice con cada clase vista y se promedian las
       probabilidades con el peso de su frecuencia en el entrenamiento
       (_proba_marginal). Los tres modelos quedan en igualdad.

10. VALIDACIÓN CRUZADA (run_crossval). Esquemas por defecto
    (CV_SCHEMES, oct 2026):
     - random    : 5 pliegues estratificados y agrupados por slope unit
     - month     : dejar un mes calendario fuera (todas las observaciones
                   de una misma fecha caen en el mismo pliegue)
     - soil      : dejar fuera un tipo de suelo (columna `suelos`)
     - landcover : dejar fuera una clase de cobertura (columna `cobertura`)
     - zones     : dejar fuera una de las 5 zonas homogéneas de lluvia
                   (CV_ZONE_COL = "zona_lluvia", Cap. 3 de la tesis). Mide
                   si el modelo se transfiere a un régimen de lluvia que
                   no vio. Las pocas slope units sin zona toman la de su
                   vecina más cercana. Con CV_ZONE_COL = None: 4
                   cuadrantes del valle.
    Suelo y cobertura son bloques en el espacio de los predictores
    ("environmental blocking", Roberts et al., 2017): preguntan si el
    modelo sirve en un tipo de terreno que no vio. La clase apartada se
    marginaliza al predecir (punto 9).
    Siguen disponibles, si se piden en CV_SCHEMES:
     - year      : dejar un año fuera
     - kmeans    : uno de k = 10 bloques espaciales (k-means sobre los
                   centroides de TODAS las slope units; Steger et al., 2024)
   Por pliegue se guardan AUROC, AP y Brier con el número de presencias
   y ausencias; además, el AUROC "pooled" de las predicciones fuera de
   pliegue de cada esquema.
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd

from pygam import LogisticGAM, s, f
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:                                    # scikit-learn >= 1.0
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:                     # pragma: no cover
    StratifiedGroupKFold = None

# ============================================================
# CONFIGURACIÓN GLOBAL (compartida por los tres paquetes)
# ============================================================

CFG = {
    # --- rutas ---
    "PATH_SU_GPKG": "../data/su_todas_con_inventario.gpkg",
    "LAYER":        "slope_units_cap5",   # None -> primera capa del gpkg
    "PLUV_META":    "../data/pluviometros_metadatos_20250506.csv",
    "RUTA_SERIES":  "../data/pluvios_horarios/",
    "ONI_PATH":     "../data/oni_diario_2010_2025.csv",
    "OUT_DIR":      "../results/montecarlo/",

    # --- columnas del gpkg ---
    "COL_TARGET": "mm_si",             # 1 = slope unit-fecha con deslizamiento
    "COL_FECHA":  "fecha_hora_evento",
    "STATIC_NUM": ["slope_mean", "curva_mean"],
    "STATIC_CAT": ["cobertura", "suelos"],

    # --- filtro de días húmedos (exposición), igual en SI y NO ---
    "UMBRAL_1D":  10.0,   # mm en 1 día
    "UMBRAL_30D": 50.0,   # mm en 30 días

    # --- lluvia del modelo (ver DECISIONES, punto 4) ---
    "LTR_DAYS": 30,       # P = R(LTR_DAYS + 1 d) - R(1 d)

    # --- buffers (ver DECISIONES, puntos 5 y 6) ---
    "MIN_DIST_M":   200.0,     # buffer espacial evento -> ausencia
    "EXCL_DAYS":    15,        # ±días alrededor de cada fecha con deslizamiento
    "EXCL_SCOPE":   "global",  # "global" | "gauge" | "su"
    "MIN_SEP_DAYS": None,      # None -> igual a EXCL_DAYS
    "MATCH_TIME":   None,      # None (aleatorio) | "month" | "year_month"
    "ABS_START":    None,      # None (todo el registro) | "2021-01-01" (inventario sistemático)

    # --- hold-out temporal ---
    # Los eventos desde esta fecha se reservan para la validación
    # independiente de los mapas dinámicos (Sección 5.4.4).
    "HOLDOUT_START": "2025-04-01",

    # --- muestreo y evaluación ---
    "RATIO_NO_SI": 2,     # ausencias : presencias
    "N_MC":        100,   # corridas Monte Carlo
    "TEST_SIZE":   0.20,  # split 80/20 (mantener sincronizado con el texto)
    "BASE_SEED":   100,
    "SAVE_SAMPLES": True, # guarda las observaciones de cada corrida (csv.gz)

    # --- lluvia ---
    "MIN_COV":  0.90,     # cobertura mínima de datos dentro de una ventana
    "H1":       24,       # horas por día

    # --- GAM ---
    "N_SPLINES": 6,
    "LAM_GRID":  np.logspace(0, 3, 5),

    # --- Regresión logística ---
    # Clase de referencia por variable categórica. Si una clave falta o su
    # valor no aparece en el entrenamiento, se usa la clase más frecuente.
    # Ejemplo: {"ENSO": "Neutro", "cobertura": "Bosques"}
    "LR_REF_LEVELS": {"ENSO": "Neutro"},

    # --- Random Forest (ajustar y reportar en la tesis) ---
    "RF_N_ESTIMATORS": 500,
    "RF_MIN_LEAF":     5,

    # --- umbrales operacionales ---
    "TPR_TARGETS": (0.70, 0.85, 0.95),

    # --- validación cruzada (run_crossval) ---
    # Esquemas disponibles: random, month, soil, landcover, zones, year, kmeans
    "CV_SCHEMES":      ("random", "month", "soil", "landcover", "zones"),
    "CV_N_RUNS":       20,     # datasets Monte Carlo evaluados con CV
    "CV_RANDOM_FOLDS": 5,
    "CV_KMEANS_K":     10,
    "CV_ZONE_COL":     "zona_lluvia",  # 5 zonas homogéneas de lluvia (Cap. 3); None -> cuadrantes
    "CV_N_ZONES":      4,      # solo si CV_ZONE_COL es None (cuadrantes del valle)
    "CV_MIN_SI_FOLD":  20,     # avisa si un pliegue de prueba tiene menos presencias
}

ENSO_MAP = {"La Niña": 0, "Neutro": 1, "El Niño": 2}

# Carpeta donde están los scripts. Las rutas RELATIVAS de CFG (y del JSON
# de MC_CFG_OVERRIDE) se resuelven desde aquí, no desde la carpeta en la
# que se lanza python: así da igual correr
#     python mc_set_c.py          (desde la carpeta code/)
#     python code/mc_set_c.py     (desde la raíz del repositorio)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTAS_ENTRADA = ("PATH_SU_GPKG", "PLUV_META", "RUTA_SERIES", "ONI_PATH")


def _aplicar_override() -> None:
    """Reemplaza claves de CFG con un JSON indicado en MC_CFG_OVERRIDE."""
    ruta = os.environ.get("MC_CFG_OVERRIDE")
    if not ruta:
        return
    with open(ruta, encoding="utf-8") as fh:
        nuevos = json.load(fh)
    desconocidas = sorted(set(nuevos) - set(CFG))
    if desconocidas:
        raise KeyError(f"Claves desconocidas en {ruta}: {desconocidas}")
    for k, v in nuevos.items():
        CFG[k] = tuple(v) if isinstance(CFG[k], tuple) else v


def _resolver_rutas() -> None:
    """Convierte las rutas relativas de CFG en absolutas desde BASE_DIR."""
    for k in RUTAS_ENTRADA + ("OUT_DIR",):
        ruta = os.path.expanduser(str(CFG[k]))
        if not os.path.isabs(ruta):
            ruta = os.path.join(BASE_DIR, ruta)
        CFG[k] = ruta


def verificar_rutas() -> None:
    """Falla al inicio, con un mensaje claro, si falta alguna entrada."""
    faltan = []
    for k in RUTAS_ENTRADA:
        existe = (os.path.isdir(CFG[k]) if k == "RUTA_SERIES"
                  else os.path.isfile(CFG[k]))
        if not existe:
            faltan.append(f"  {k}: {CFG[k]}")
    if faltan:
        raise FileNotFoundError(
            "No encuentro estas entradas:\n" + "\n".join(faltan)
            + f"\nCarpeta de los scripts: {BASE_DIR}"
            + f"\nCarpeta desde la que se lanzó python: {os.getcwd()}"
            + "\nRevisa CFG en mc_common.py o el JSON de MC_CFG_OVERRIDE.")


_aplicar_override()
_resolver_rutas()
if CFG["MIN_SEP_DAYS"] is None:
    CFG["MIN_SEP_DAYS"] = CFG["EXCL_DAYS"]


# ============================================================
# LOGGING
# ============================================================

def setup_logging(out_dir: str, tag: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{tag}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a", encoding="utf-8"),
                  logging.StreamHandler()],
    )
    logging.info("=" * 70)
    logging.info("INICIO %s: %s", tag, datetime.now().isoformat(timespec="seconds"))
    for k in RUTAS_ENTRADA + ("OUT_DIR",):
        logging.info("  %-12s = %s", k, CFG[k])
    verificar_rutas()
    logging.info("Reglas temporales: EXCL_DAYS=%s | EXCL_SCOPE=%s | "
                 "MIN_SEP_DAYS=%s | MATCH_TIME=%s | ABS_START=%s | LTR_DAYS=%s",
                 CFG["EXCL_DAYS"], CFG["EXCL_SCOPE"], CFG["MIN_SEP_DAYS"],
                 CFG["MATCH_TIME"], CFG["ABS_START"], CFG["LTR_DAYS"])


# ============================================================
# 1) SLOPE UNITS E INVENTARIO
# ============================================================

# Nombres candidatos para el identificador de slope unit, por prioridad.
# El gpkg del Capítulo 4 usa 'su_id' o 'Id'; r.slopeunits suele dejar 'cat'.
SU_ID_CANDIDATOS = ("su_uid", "su_id", "SU_ID", "Id", "id", "cat", "DN", "fid")

# Todas las filas de evento del gpkg, ANTES del hold-out y de cualquier
# filtro. El buffer temporal se construye con ellas (ver DECISIONES, 5).
_EVENTS_ALL: Optional[gpd.GeoDataFrame] = None


def asignar_su_uid(su: gpd.GeoDataFrame,
                   avisar: bool = True) -> gpd.GeoDataFrame:
    """Garantiza una columna `su_uid` que identifica la UNIDAD, no la fila.

    Es una distinción crítica. El gpkg trae una fila por combinación slope
    unit-evento, así que una unidad con tres deslizamientos ocupa tres filas
    y las tres deben compartir el mismo identificador. De `su_uid` dependen:

      * el split agrupado, que separa entrenamiento y prueba por unidad
        para que la misma ladera no aparezca en ambos lados;
      * la separación mínima entre observaciones de una misma unidad;
      * los bloques espaciales de la validación cruzada.

    Si `su_uid` fuera el índice de fila, cada fila sería su propio grupo: el
    split se volvería aleatorio y el buffer quedaría incompleto. Por eso aquí
    nunca se usa el índice; si no hay identificador real se deriva de la
    geometría, que sí es estable dentro de una misma lectura del archivo.
    """
    su = su.copy()

    if "su_uid" not in su.columns:
        cand = next((c for c in SU_ID_CANDIDATOS if c in su.columns), None)
        if cand is not None:
            su["su_uid"] = su[cand]
            logging.info("su_uid tomado de la columna '%s'", cand)
        else:
            # Último recurso: huella de la geometría. Las filas duplicadas por
            # el spatial join comparten polígono, así que comparten huella.
            su["su_uid"] = pd.factorize(su.geometry.apply(lambda g: g.wkb))[0]
            logging.warning(
                "El gpkg no tiene ninguna de %s. su_uid se derivó de la "
                "geometría. Columnas disponibles: %s",
                list(SU_ID_CANDIDATOS), sorted(su.columns.tolist()))

    # Diagnóstico: si cada fila tiene su propio uid pero hay unidades con
    # varios eventos, el identificador está mal y el split no protegería nada.
    n_filas, n_uid = len(su), su["su_uid"].nunique()
    if avisar:
        logging.info("su_uid: %d filas | %d unidades distintas | "
                     "%d filas extra por unidades multi-evento",
                     n_filas, n_uid, n_filas - n_uid)
        if n_filas == n_uid and (su.get(CFG["COL_TARGET"], 0) == 1).sum() > 0:
            logging.warning(
                "su_uid es único en todas las filas. Si el join duplicó "
                "unidades con varios eventos, el identificador es incorrecto "
                "y el split agrupado no evitaría fugas. Verifícalo.")
    return su


def load_slope_units() -> gpd.GeoDataFrame:
    """Carga el gpkg de slope units, valida columnas, CRS y hold-out."""
    global _EVENTS_ALL
    su = (gpd.read_file(CFG["PATH_SU_GPKG"], layer=CFG["LAYER"])
          if CFG["LAYER"] else gpd.read_file(CFG["PATH_SU_GPKG"]))

    faltan = [c for c in [CFG["COL_TARGET"], CFG["COL_FECHA"],
                          *CFG["STATIC_NUM"], *CFG["STATIC_CAT"]]
              if c not in su.columns]
    if faltan:
        raise KeyError(
            f"Columnas ausentes en el gpkg: {faltan}. "
            f"Disponibles: {sorted(su.columns.tolist())}")

    if su.crs is None:
        raise ValueError("El gpkg no tiene CRS.")
    if su.crs.is_geographic:
        su = su.to_crs("EPSG:3116")   # metros, para los buffers

    su[CFG["COL_FECHA"]] = pd.to_datetime(su[CFG["COL_FECHA"]], errors="coerce")
    su = asignar_su_uid(su)

    es_evento = su[CFG["COL_TARGET"]] == 1
    _EVENTS_ALL = su[es_evento & su[CFG["COL_FECHA"]].notna()].copy()
    logging.info("Inventario completo (antes de hold-out y filtros): %d "
                 "filas de evento | %d fechas distintas",
                 len(_EVENTS_ALL),
                 _EVENTS_ALL[CFG["COL_FECHA"]].dt.normalize().nunique())

    # ---------------------------------------------------------------
    # HOLD-OUT TEMPORAL
    # Solo se filtran las FILAS DE EVENTO. Las filas de ausencia tienen
    # fecha NaT y son el pool espacial de los paquetes B y C, así que
    # deben conservarse todas.
    # ---------------------------------------------------------------
    corte = pd.Timestamp(CFG["HOLDOUT_START"])
    fuera = es_evento & (su[CFG["COL_FECHA"]] >= corte)

    if fuera.any():
        reservados = su[fuera].copy()
        os.makedirs(CFG["OUT_DIR"], exist_ok=True)
        (reservados.drop(columns="geometry", errors="ignore")
         .to_csv(os.path.join(CFG["OUT_DIR"], "holdout_events.csv"),
                 index=False))
        logging.info("Hold-out desde %s: %d eventos reservados -> %s",
                     corte.date(), int(fuera.sum()),
                     os.path.join(CFG["OUT_DIR"], "holdout_events.csv"))
        su = su[~fuera].copy()

    n_si = int((su[CFG["COL_TARGET"]] == 1).sum())
    logging.info("Slope units: %d | filas evento para entrenar: %d",
                 len(su), n_si)
    return su


def all_events() -> gpd.GeoDataFrame:
    """Todas las filas de evento (incluye hold-out y filtradas)."""
    if _EVENTS_ALL is None:
        raise RuntimeError("Llama primero a load_slope_units().")
    return _EVENTS_ALL


def load_holdout_events() -> pd.DataFrame:
    """Lee los eventos reservados por el hold-out (validación de mapas)."""
    path = os.path.join(CFG["OUT_DIR"], "holdout_events.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe {path}. Corre primero load_slope_units().")
    df = pd.read_csv(path)
    df[CFG["COL_FECHA"]] = pd.to_datetime(df[CFG["COL_FECHA"]], errors="coerce")
    return df


# ============================================================
# 2) SERIES DE PLUVIÓMETROS
# ============================================================

def load_gauge_series(cod: int) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """Serie horaria de un pluviómetro.

    Devuelve (cs, cv):
        cs : cumsum de lluvia (huecos tratados como 0 SOLO para la
             aritmética de la resta; cv recuerda dónde faltaba dato)
        cv : cumsum de horas con dato, para el control de cobertura
    """
    path = os.path.join(CFG["RUTA_SERIES"], f"H_Datos_Procesados_Est_{cod}.csv")
    if not os.path.exists(path):
        return None, None

    df = pd.read_csv(path, usecols=["Fecha", "P"], parse_dates=["Fecha"])
    df = df.dropna(subset=["Fecha"])
    n_dup = int(df["Fecha"].duplicated().sum())

    # Duplicados -> max() (ver DECISIONES, punto 1). Huecos -> NaN.
    serie_h = df.groupby("Fecha")["P"].max().sort_index().asfreq("h")

    valida = serie_h.notna()
    cs = serie_h.fillna(0.0).cumsum().astype(np.float32)
    cv = valida.cumsum().astype(np.int32)

    pct = 100.0 * valida.sum() / max(len(serie_h), 1)
    logging.info("  Est. %4d: %s -> %s | %5.1f%% con dato | %d duplicados",
                 cod, serie_h.index.min().date(), serie_h.index.max().date(),
                 pct, n_dup)
    return cs, cv


def build_gauge_cache(codigos: List[int]) -> Dict[int, Tuple[pd.Series, pd.Series]]:
    """Carga y cachea (cs, cv) de todos los pluviómetros pedidos."""
    cache = {}
    for cod in sorted(set(int(c) for c in codigos if pd.notna(c))):
        cs, cv = load_gauge_series(cod)
        if cs is not None and len(cs) > 0:
            cache[cod] = (cs, cv)
    logging.info("Pluviómetros con serie: %d", len(cache))
    return cache


def _pos_at(cs: pd.Series, tstamp) -> int:
    """Posición del timestamp en el índice horario (pad hacia atrás)."""
    t = pd.Timestamp(tstamp).floor("h")
    if t in cs.index:
        return cs.index.get_loc(t)
    loc = cs.index.get_indexer([t], method="pad")
    return int(loc[0])          # -1 si t es anterior al inicio de la serie


def rain_at(cs: pd.Series, cv: pd.Series, tstamp, k_days: int) -> float:
    """Lluvia acumulada en los k_days*24 h que terminan en tstamp.

    NaN si el timestamp cae fuera de la serie, si la ventana se sale del
    registro o si la cobertura de datos es menor que MIN_COV.
    """
    if cs is None or cs.empty:
        return np.nan
    pos = _pos_at(cs, tstamp)
    lag = k_days * CFG["H1"]
    if pos < 0 or pos - lag < 0:
        return np.nan
    horas_ok = int(cv.iloc[pos] - cv.iloc[pos - lag])
    if horas_ok < CFG["MIN_COV"] * lag:
        return np.nan
    return float(cs.iloc[pos] - cs.iloc[pos - lag])


def rain_profile(cs: pd.Series, cv: pd.Series, tstamp, max_days: int = 97) -> np.ndarray:
    """Acumulados de 1..max_days días terminando en tstamp (para el barrido).

    Vectorizado: una resta de cumsum por observación. Devuelve un array
    de longitud max_days con NaN donde la cobertura no alcanza.
    """
    out = np.full(max_days, np.nan, dtype=float)
    if cs is None or cs.empty:
        return out
    pos = _pos_at(cs, tstamp)
    if pos < 0:
        return out
    lags = np.arange(1, max_days + 1) * CFG["H1"]
    ok = pos - lags >= 0
    if not ok.any():
        return out
    lags_ok = lags[ok]
    vals  = cs.iloc[pos] - cs.iloc[pos - lags_ok].to_numpy()
    horas = cv.iloc[pos] - cv.iloc[pos - lags_ok].to_numpy()
    vals = np.where(horas >= CFG["MIN_COV"] * lags_ok, vals, np.nan)
    out[ok] = vals
    return out


def rain_windows() -> List[int]:
    """Ventanas (días) que necesita cada observación: filtro húmedo + T y P."""
    return sorted({1, 30, CFG["LTR_DAYS"] + 1})


def add_T_P(df: pd.DataFrame) -> pd.DataFrame:
    """T (STR, 1 d) y P (LTR, LTR_DAYS d) sin solapamiento (DECISIONES, 4)."""
    df = df.copy()
    k = CFG["LTR_DAYS"] + 1
    df["T"] = df["1d"].astype(float)
    df["P"] = (df[f"{k}d"].astype(float) - df["1d"].astype(float)).clip(lower=0)
    return df


# ============================================================
# 3) BUFFER TEMPORAL Y CANDIDATOS DE FECHAS HÚMEDAS
# ============================================================

def _to_days(ts) -> np.ndarray:
    """Fechas como enteros (días desde 1970-01-01), para comparar rápido."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Index(ts)))
    return idx.normalize().values.astype("datetime64[D]").astype(np.int64)


def excluded_dates_global(fechas_evento, excl_days: int) -> pd.Index:
    """±excl_days alrededor de CADA fecha de evento (como objetos date)."""
    fechas = pd.to_datetime(pd.Series(list(fechas_evento))).dropna()
    bloques = [pd.date_range(d.normalize() - pd.Timedelta(days=excl_days),
                             d.normalize() + pd.Timedelta(days=excl_days),
                             freq="D").date
               for d in fechas]
    return pd.Index(np.unique(np.concatenate(bloques))) if bloques else pd.Index([])


def excluded_dates_by_su(eventos: pd.DataFrame, excl_days: int) -> Dict:
    """±excl_days alrededor de los eventos de CADA slope unit."""
    out = {}
    for uid, g in eventos.groupby("su_uid"):
        out[uid] = excluded_dates_global(g[CFG["COL_FECHA"]], excl_days)
    return out


def build_temporal_exclusion(scope: str, excl_days: int,
                             gpl: Optional[gpd.GeoDataFrame] = None,
                             cache: Optional[Dict] = None) -> Dict:
    """Fechas vetadas para las ausencias según EXCL_SCOPE.

    Usa TODAS las filas de evento del gpkg (all_events): también las que
    el filtro húmedo descartó y las del hold-out, porque son fechas con
    deslizamiento conocidas aunque no entren al modelo.

    Devuelve un dict con una sola clave no vacía:
        {"global": Index}      scope = "global"
        {"by_gauge": {cod: Index}}  scope = "gauge"
        {"by_su": {uid: Index}}     scope = "su"
    """
    ev = all_events()
    out = {"scope": scope, "global": None, "by_gauge": None, "by_su": None}
    if scope == "global":
        out["global"] = excluded_dates_global(ev[CFG["COL_FECHA"]], excl_days)
        report_exclusion(out["global"])
    elif scope == "gauge":
        if gpl is None or cache is None:
            raise ValueError("EXCL_SCOPE='gauge' necesita gpl y cache.")
        evg = nearest_gauge(ev, gpl, set(cache.keys()))
        evg = evg.dropna(subset=["Codigo_pluvio"])
        out["by_gauge"] = {
            int(cod): excluded_dates_global(g[CFG["COL_FECHA"]], excl_days)
            for cod, g in evg.groupby("Codigo_pluvio")}
        logging.info("Buffer temporal por pluviómetro: %d pluviómetros con "
                     "fechas vetadas", len(out["by_gauge"]))
    elif scope == "su":
        out["by_su"] = excluded_dates_by_su(ev, excl_days)
        logging.info("Buffer temporal por slope unit: %d unidades con "
                     "fechas vetadas", len(out["by_su"]))
    else:
        raise ValueError(f"EXCL_SCOPE desconocido: {scope}")
    return out


def report_exclusion(excluded: pd.Index, start: Optional[str] = None) -> pd.DataFrame:
    """Registra qué fracción del calendario elimina el buffer global.

    Es un diagnóstico para el texto: con un inventario concentrado en
    pocos años, un buffer global puede vaciar temporadas completas y
    empujar las ausencias a otros años o meses.
    """
    start = start or CFG.get("ABS_START") or "2012-01-01"
    fin = pd.Timestamp(CFG["HOLDOUT_START"]) - pd.Timedelta(days=1)
    cal = pd.date_range(start, fin, freq="D")
    vetado = pd.Series(pd.Index(cal.date).isin(excluded), index=cal)
    por_anio = vetado.groupby(vetado.index.year).mean()
    lluvia = vetado[vetado.index.month.isin([4, 5, 6, 9, 10, 11])]
    logging.info("Buffer ±%d d: %.1f%% de los días entre %s y %s vetados",
                 CFG["EXCL_DAYS"], 100 * vetado.mean(), cal[0].date(), fin.date())
    logging.info("  por año (%% vetado): %s",
                 {int(k): round(100 * v, 1) for k, v in por_anio.items()})
    logging.info("  temporadas de lluvia (AMJ+SON) vetadas: %.1f%%",
                 100 * lluvia.mean())
    tabla = por_anio.rename("frac_vetada").to_frame()
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)
    tabla.to_csv(os.path.join(CFG["OUT_DIR"], "buffer_temporal_por_anio.csv"))
    return tabla


def wet_candidates(cache: Dict[int, Tuple[pd.Series, pd.Series]],
                   excluded_dates: Optional[pd.Index] = None,
                   excluded_by_gauge: Optional[Dict[int, pd.Index]] = None,
                   ) -> Dict[int, pd.DatetimeIndex]:
    """Timestamps horarios que cumplen el filtro de días húmedos.

    Para cada pluviómetro: 1d > UMBRAL_1D y 30d > UMBRAL_30D, con la
    cobertura mínima en ambas ventanas. Se descartan además las fechas
    posteriores a HOLDOUT_START (segundo punto del hold-out temporal;
    sin esto las ausencias se sortearían dentro del periodo reservado),
    las anteriores a ABS_START si se fija (periodo con inventario
    sistemático), las fechas vetadas globalmente (excluded_dates) y las
    vetadas para ese pluviómetro (excluded_by_gauge).
    """
    H1, H30 = CFG["H1"], 30 * CFG["H1"]
    corte = pd.Timestamp(CFG["HOLDOUT_START"])
    inicio = pd.Timestamp(CFG["ABS_START"]) if CFG.get("ABS_START") else None
    out = {}
    for cod, (cs, cv) in cache.items():
        ll_1d  = cs - cs.shift(H1)
        ll_30d = cs - cs.shift(H30)
        cov_1d  = (cv - cv.shift(H1))  >= CFG["MIN_COV"] * H1
        cov_30d = (cv - cv.shift(H30)) >= CFG["MIN_COV"] * H30

        ok = ((ll_1d > CFG["UMBRAL_1D"]) & (ll_30d > CFG["UMBRAL_30D"])
              & cov_1d & cov_30d)
        ok &= pd.Series(cs.index < corte, index=cs.index)   # hold-out temporal
        if inicio is not None:
            ok &= pd.Series(cs.index >= inicio, index=cs.index)
        dias = pd.Index(cs.index.normalize().date)
        if excluded_dates is not None and len(excluded_dates) > 0:
            ok &= ~dias.isin(excluded_dates)
        if excluded_by_gauge:
            veto = excluded_by_gauge.get(int(cod))
            if veto is not None and len(veto) > 0:
                ok &= ~dias.isin(veto)

        cand = cs.index[ok.fillna(False).to_numpy()]
        if len(cand):
            out[cod] = cand
    logging.info("Pluviómetros con fechas candidatas (%s a %s): %d | "
                 "horas candidatas: %d",
                 inicio.date() if inicio is not None else "inicio del registro",
                 corte.date(), len(out), int(sum(len(v) for v in out.values())))
    return out


def _period_keys(idx: pd.DatetimeIndex, match: str) -> np.ndarray:
    idx = pd.DatetimeIndex(idx)
    if match == "month":
        return np.asarray(idx.month, dtype=np.int64)
    if match == "year_month":
        return np.asarray(idx.year * 100 + idx.month, dtype=np.int64)
    raise ValueError(f"MATCH_TIME desconocido: {match}")


class CandidateSampler:
    """Sortea instantes húmedos por pluviómetro respetando las reglas.

    Parameters
    ----------
    cand  : {codigo: DatetimeIndex} ya filtrado por wet_candidates()
    match : None (aleatorio sobre todo el registro), "month" o
            "year_month" (imita la distribución de las presencias)
    presence_times : fechas de las presencias, para los pesos de `match`

    Las reglas que aplica pick():
      * las fechas elegidas para una misma slope unit quedan separadas
        más de MIN_SEP_DAYS días entre sí y de `taken_days`;
      * `banned_days` (enteros de día) quedan vetados para esa llamada.
    """

    def __init__(self, cand: Dict[int, pd.DatetimeIndex],
                 match: Optional[str] = None,
                 presence_times: Optional[Sequence] = None):
        self.cand = cand
        self.match = match
        self.days = {c: _to_days(ix) for c, ix in cand.items()}
        self.weights: Optional[pd.Series] = None
        self.by_period: Dict[int, Dict[int, np.ndarray]] = {}
        self.n_fallback = 0
        if match:
            if presence_times is None:
                raise ValueError("MATCH_TIME necesita presence_times.")
            k_pres = _period_keys(pd.to_datetime(pd.Index(presence_times)), match)
            self.weights = pd.Series(k_pres).value_counts(normalize=True)
            for c, ix in cand.items():
                k = _period_keys(ix, match)
                orden = np.argsort(k, kind="stable")
                k_ord = k[orden]
                cortes = np.flatnonzero(np.diff(k_ord)) + 1
                grupos = np.split(orden, cortes)
                claves = k_ord[np.r_[0, cortes]] if len(k_ord) else []
                self.by_period[c] = {int(p): g for p, g in zip(claves, grupos)}

    def _draw_index(self, cod: int, rng: np.random.Generator) -> int:
        n = len(self.cand[cod])
        if not self.match:
            return int(rng.integers(n))
        dispon = self.by_period.get(cod, {})
        ps = [p for p in self.weights.index if int(p) in dispon]
        if not ps:
            self.n_fallback += 1
            return int(rng.integers(n))
        w = self.weights.loc[ps].to_numpy(dtype=float)
        p_sel = int(ps[int(rng.choice(len(ps), p=w / w.sum()))])
        grupo = dispon[p_sel]
        return int(grupo[int(rng.integers(len(grupo)))])

    def pick(self, cod: int, n: int, rng: np.random.Generator,
             taken_days: Sequence[int] = (),
             banned_days: Optional[set] = None,
             max_draws: int = 5000) -> List[pd.Timestamp]:
        """Hasta n instantes del pluviómetro `cod` que cumplen las reglas."""
        if n <= 0 or cod not in self.cand or len(self.cand[cod]) == 0:
            return []
        sep = CFG["MIN_SEP_DAYS"]
        tomados = [int(d) for d in taken_days]
        dias = self.days[cod]
        out = []
        for _ in range(max_draws):
            if len(out) >= n:
                break
            i = self._draw_index(cod, rng)
            d = int(dias[i])
            if banned_days and d in banned_days:
                continue
            if any(abs(d - t) <= sep for t in tomados):
                continue
            out.append(pd.Timestamp(self.cand[cod][i]))
            tomados.append(d)
        return out


def group_events_by_su(su_si: pd.DataFrame) -> List[Dict]:
    """Una entrada por slope unit con evento: fila base, pluviómetro y fechas."""
    grupos = []
    for uid, g in su_si.groupby("su_uid", sort=False):
        grupos.append({
            "su_uid": uid,
            "row": g.iloc[0],
            "cod": int(g["Codigo_pluvio"].iloc[0]),
            "event_days": _to_days(g[CFG["COL_FECHA"]]),
            "n_events": len(g),
        })
    return grupos


def sample_same_su_absences(grupos: List[Dict], sampler: CandidateSampler,
                            rng: np.random.Generator,
                            excl: Optional[Dict] = None) -> pd.DataFrame:
    """Ausencias del paquete A: misma slope unit, otra fecha húmeda.

    Por cada unidad se piden RATIO_NO_SI ausencias por evento, separadas
    más de MIN_SEP_DAYS días entre sí y de los eventos de la unidad.
    Con EXCL_SCOPE = "su" se vetan además los ±EXCL_DAYS días alrededor
    de los eventos de esa unidad (con "global" o "gauge" el veto ya viene
    aplicado en los candidatos).
    """
    por_su = (excl or {}).get("by_su") or {}
    filas, faltan = [], 0
    for G in grupos:
        need = CFG["RATIO_NO_SI"] * G["n_events"]
        banned = None
        if G["su_uid"] in por_su:
            banned = set(_to_days(pd.to_datetime(pd.Index(por_su[G["su_uid"]]))))
        picks = sampler.pick(G["cod"], need, rng,
                             taken_days=G["event_days"], banned_days=banned)
        faltan += need - len(picks)
        for t in picks:
            fila = G["row"].drop(labels=["geometry"], errors="ignore").to_dict()
            fila[CFG["COL_FECHA"]] = pd.Timestamp(t)
            fila[CFG["COL_TARGET"]] = 0
            fila["si_no"] = 0
            filas.append(fila)
    if faltan:
        logging.warning("  %d ausencias no se pudieron sortear (pocas fechas "
                        "candidatas en algunas unidades)", faltan)
    return pd.DataFrame(filas)


# ============================================================
# 4) ASIGNACIÓN DE PLUVIÓMETRO Y ONI
# ============================================================

def read_pluvios_gdf(target_crs) -> gpd.GeoDataFrame:
    pl = pd.read_csv(CFG["PLUV_META"])
    pl["FechaInstalacion"] = pd.to_datetime(pl["FechaInstalacion"], errors="coerce")
    gpl = gpd.GeoDataFrame(
        pl, geometry=gpd.points_from_xy(pl["Longitude"], pl["Latitude"]),
        crs="EPSG:4326").to_crs(target_crs)
    return gpl[["Codigo", "FechaInstalacion", "geometry"]].copy()


def nearest_gauge(su_gdf: gpd.GeoDataFrame, gpl: gpd.GeoDataFrame,
                  valid_codes: set) -> gpd.GeoDataFrame:
    """Pluviómetro más cercano al centroide de cada slope unit.

    Guarda también la distancia (dist_pluv_m): repórtala en la tesis
    (mediana y máximo) porque sostiene el supuesto de representatividad.
    OJO: no hay respaldo. Si el pluviómetro más cercano no tiene dato en
    la fecha de la observación, la lluvia queda NaN y la observación se
    descarta; no se busca el siguiente pluviómetro.
    """
    su_gdf = su_gdf.copy()
    gpl = gpl[gpl["Codigo"].astype(int).isin(valid_codes)].reset_index(drop=True)
    if gpl.empty:
        su_gdf["Codigo_pluvio"] = np.nan
        su_gdf["dist_pluv_m"] = np.nan
        return su_gdf

    cent = su_gdf.geometry.centroid
    joined = gpd.sjoin_nearest(
        gpd.GeoDataFrame(geometry=cent, crs=su_gdf.crs),
        gpl, how="left", distance_col="dist_pluv_m")
    # sjoin_nearest puede duplicar si hay empates exactos; nos quedamos con el 1o
    joined = joined[~joined.index.duplicated(keep="first")]
    su_gdf["Codigo_pluvio"] = joined["Codigo"].astype("Int64").to_numpy()
    su_gdf["dist_pluv_m"]   = joined["dist_pluv_m"].to_numpy()
    return su_gdf


def merge_oni(df: pd.DataFrame) -> pd.DataFrame:
    """Añade ONI y fase ENSO por fecha, y el código numérico ENSO_code."""
    oni = pd.read_csv(CFG["ONI_PATH"], parse_dates=["date"])
    oni["date"] = oni["date"].dt.normalize()
    df = df.copy()
    df["date"] = pd.to_datetime(df[CFG["COL_FECHA"]]).dt.normalize()
    for col in ("ONI", "ENSO"):
        if col in df.columns:
            df = df.drop(columns=[col])
    df = df.merge(oni[["date", "ONI", "ENSO"]], on="date", how="left").drop(columns=["date"])

    # astype("string") mantiene <NA> real: con astype(str) los faltantes
    # se convertirían en la cadena "nan" y pasarían como una categoría más.
    enso = df["ENSO"].astype("string").str.strip().replace({"Neutral": "Neutro"})
    enso = enso.where(enso.isin(list(ENSO_MAP.keys())))   # lo demás -> <NA>

    df["ENSO"] = enso
    df["ENSO_code"] = enso.map(ENSO_MAP).astype("Int64")
    n_bad = int(enso.isna().sum())
    if n_bad:
        logging.warning("  %d observaciones sin fase ENSO (fecha fuera de la "
                        "tabla ONI); se descartan en run_montecarlo", n_bad)
    return df


def add_rain(df: pd.DataFrame, cache, k_list: Optional[List[int]] = None) -> pd.DataFrame:
    """Añade columnas '1d', '30d', ... usando el pluviómetro asignado."""
    k_list = rain_windows() if k_list is None else k_list
    df = df.copy()
    for k in k_list:
        df[f"{k}d"] = np.nan
    for cod, idxs in df.groupby("Codigo_pluvio").groups.items():
        if pd.isna(cod) or int(cod) not in cache:
            continue
        cs, cv = cache[int(cod)]
        for i in idxs:
            t = df.at[i, CFG["COL_FECHA"]]
            for k in k_list:
                df.at[i, f"{k}d"] = rain_at(cs, cv, t, k)
    return df


def apply_wet_filter(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Filtro de exposición (1d > 10, 30d > 50), registrando descartes."""
    n0 = len(df)
    df = df[(df["1d"] > CFG["UMBRAL_1D"]) & (df["30d"] > CFG["UMBRAL_30D"])].copy()
    if n0 - len(df) > 0:
        logging.info("  filtro húmedo %s: descartadas %d/%d (%.1f%%)",
                     label, n0 - len(df), n0, 100.0 * (n0 - len(df)) / max(n0, 1))
    return df


# ============================================================
# 5) MODELOS: la misma interfaz para LR, GAM y RF
# ============================================================
#
# Los tres reciben un DataFrame con las columnas de features y devuelven
# probabilidades. La regresión logística usa codificación con clase de
# referencia; el RF, one-hot completo; el GAM, f() para las categóricas,
# que es su forma nativa de tratarlas.

def _mapear_no_vistas(serie: pd.Series, conocidas: set, reemplazo: str,
                      nombre: str) -> pd.Series:
    """Reemplaza categorías no vistas en el entrenamiento (DECISIONES, 9)."""
    serie = serie.astype(str)
    nuevas = ~serie.isin(conocidas)
    if nuevas.any():
        logging.debug("  %s: %d valores no vistos en el entrenamiento -> '%s'",
                      nombre, int(nuevas.sum()), reemplazo)
        serie = serie.where(~nuevas, reemplazo)
    return serie


class LRWrapper:
    """Regresión logística (L2, C = 1) con una clase de referencia por
    variable categórica, para leer los odds ratios respecto a ella."""

    def __init__(self, num_cols: List[str], cat_cols: List[str], seed: int):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.seed = seed
        self.refs_: Dict[str, str] = {}
        self.levels_: Dict[str, set] = {}
        self.pipe_: Optional[Pipeline] = None

    def _prep(self, Xdf: pd.DataFrame) -> pd.DataFrame:
        X = Xdf[self.num_cols + self.cat_cols].copy()
        for c in self.cat_cols:
            X[c] = _mapear_no_vistas(X[c], self.levels_[c], self.refs_[c], c)
        return X

    def fit(self, Xdf: pd.DataFrame, y: np.ndarray):
        pedidas = CFG.get("LR_REF_LEVELS") or {}
        for c in self.cat_cols:
            vals = Xdf[c].astype(str)
            self.levels_[c] = set(vals.unique())
            ref = pedidas.get(c)
            if ref is None or ref not in self.levels_[c]:
                ref = vals.value_counts().idxmax()
            self.refs_[c] = str(ref)
        pre = ColumnTransformer([
            ("num", StandardScaler(), self.num_cols),
            ("cat", OneHotEncoder(drop=[self.refs_[c] for c in self.cat_cols],
                                  handle_unknown="error"), self.cat_cols),
        ])
        self.pipe_ = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=2000, random_state=self.seed))])
        self.pipe_.fit(self._prep(Xdf), y)
        return self

    def predict_proba(self, Xdf: pd.DataFrame) -> np.ndarray:
        return self.pipe_.predict_proba(self._prep(Xdf))

    @property
    def named_steps(self):
        """Compatibilidad con el código que leía model.named_steps[...]."""
        return self.pipe_.named_steps

    def odds_ratios(self) -> pd.DataFrame:
        """Coeficientes y odds ratios, con la clase de referencia de cada
        variable categórica (para la figura de odds ratios)."""
        pre = self.pipe_.named_steps["pre"]
        try:
            nombres = list(pre.get_feature_names_out())
        except AttributeError:                       # sklearn < 1.0
            nombres = [f"x{i}" for i in range(
                self.pipe_.named_steps["clf"].coef_.shape[1])]
        coef = self.pipe_.named_steps["clf"].coef_.ravel()
        tabla = pd.DataFrame({"feature": nombres, "coef": coef,
                              "odds_ratio": np.exp(coef)})
        tabla["referencia"] = ""
        for c, r in self.refs_.items():
            tabla.loc[tabla["feature"].str.startswith(f"cat__{c}_"),
                      "referencia"] = r
        return tabla


class GamWrapper:
    """Envuelve LogisticGAM con la interfaz fit/predict_proba(DataFrame)."""

    def __init__(self, num_cols: List[str], cat_cols: List[str]):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.cat_maps: Dict[str, Dict] = {}
        self.cat_mode: Dict[str, str] = {}
        self.gam: Optional[LogisticGAM] = None
        self.best_lam: Optional[float] = None

    def _terms(self):
        n = CFG["N_SPLINES"]
        terms = s(0, n_splines=n)
        for j in range(1, len(self.num_cols)):
            terms += s(j, n_splines=n)
        for j in range(len(self.num_cols),
                       len(self.num_cols) + len(self.cat_cols)):
            terms += f(j)
        return terms

    def _to_X(self, Xdf: pd.DataFrame) -> np.ndarray:
        cols = [Xdf[c].astype(float).to_numpy() for c in self.num_cols]
        for c in self.cat_cols:
            m = self.cat_maps[c]
            v = _mapear_no_vistas(Xdf[c], set(m), self.cat_mode[c], c)
            cols.append(v.map(m).astype(float).to_numpy())
        return np.column_stack(cols)

    def _ncat(self) -> int:
        return len(self.num_cols)

    def _ajustar_no_vistos(self, X_tr: np.ndarray, X_val: np.ndarray) -> np.ndarray:
        """En el split interno 70/30, un código ausente del 70 % rompe pyGAM
        al predecir el 30 %: se reemplaza por la moda del 70 %."""
        X_val = X_val.copy()
        for j in range(self._ncat(), X_tr.shape[1]):
            vistos = np.unique(X_tr[:, j])
            fuera = ~np.isin(X_val[:, j], vistos)
            if fuera.any():
                vals, cnt = np.unique(X_tr[:, j], return_counts=True)
                X_val[fuera, j] = vals[np.argmax(cnt)]
        return X_val

    def fit(self, Xdf: pd.DataFrame, y: np.ndarray, seed: int = 42):
        for c in self.cat_cols:
            vals = Xdf[c].astype(str)
            cats = sorted(vals.unique())
            self.cat_maps[c] = {v: i for i, v in enumerate(cats)}
            self.cat_mode[c] = vals.value_counts().idxmax()
        X = self._to_X(Xdf)
        # lambda elegido SOLO dentro del train (split interno 70/30)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=seed)
        X_val = self._ajustar_no_vistos(X_tr, X_val)
        best_lam, best_auc = float(CFG["LAM_GRID"][0]), -np.inf
        for lam in CFG["LAM_GRID"]:
            g = LogisticGAM(self._terms(), lam=float(lam)).fit(X_tr, y_tr)
            auc = roc_auc_score(y_val, g.predict_proba(X_val))
            if auc > best_auc:
                best_auc, best_lam = auc, float(lam)
        self.gam = LogisticGAM(self._terms(), lam=best_lam).fit(X, y)
        self.best_lam = best_lam
        return self

    def predict_proba(self, Xdf: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.gam.predict_proba(self._to_X(Xdf)))


def make_models(num_cols: List[str], cat_cols: List[str], seed: int) -> Dict:
    """Los tres modelos con la misma interfaz DataFrame -> probas."""
    rf = Pipeline([
        ("pre", ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])),
        ("clf", RandomForestClassifier(
            n_estimators=CFG["RF_N_ESTIMATORS"],
            min_samples_leaf=CFG["RF_MIN_LEAF"],
            n_jobs=-1, random_state=seed)),
    ])
    return {"LR": LRWrapper(num_cols, cat_cols, seed),
            "GAM": GamWrapper(num_cols, cat_cols),
            "RF": rf}


def fit_model(model, Xdf: pd.DataFrame, y: np.ndarray, seed: int):
    if isinstance(model, GamWrapper):
        return model.fit(Xdf, y, seed=seed)
    return model.fit(Xdf, y)


def _proba1(model, Xdf: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(Xdf)
    p = np.asarray(p)
    return p[:, 1] if p.ndim == 2 else p


# ============================================================
# 6) MÉTRICAS, UMBRALES E IMPORTANCIA
# ============================================================

def eval_metrics(y_true, y_prob, thr: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    pofd      = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "auc":   float(roc_auc_score(y_true, y_prob)),
        "ap":    float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "f1":    float(f1_score(y_true, y_pred, zero_division=0)),
        "bacc":  float(balanced_accuracy_score(y_true, y_prob >= thr)),
        "recall": float(recall), "precision": float(precision),
        "pofd": float(pofd), "hk": float(recall - pofd),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def thresholds_at_tpr(y_true, y_prob) -> Dict[str, Dict[str, float]]:
    """Cortes de probabilidad en TPR objetivo + óptimo de Youden.

    OJO: el valor del corte depende de la relación 2:1 del muestreo;
    reportarlo por su TPR objetivo, no por su valor absoluto.
    """
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    out = {}
    for tt in CFG["TPR_TARGETS"]:
        idx = np.where(tpr >= tt)[0]
        i = int(idx[0]) if len(idx) else int(np.argmax(tpr))
        out[f"P_TPR{int(round(tt*100))}"] = {
            "threshold": float(thr[i]), "tpr": float(tpr[i]),
            "fpr": float(fpr[i]), "tnr": float(1 - fpr[i])}
    j = int(np.argmax(tpr - fpr))
    out["P_OPT"] = {"threshold": float(thr[j]), "tpr": float(tpr[j]),
                    "fpr": float(fpr[j]), "tnr": float(1 - fpr[j]),
                    "youden_J": float(tpr[j] - fpr[j])}
    return out


def permutation_importance(model, X_test: pd.DataFrame, y_test,
                           n_perm: int = 50, seed: int = 0) -> Dict[str, float]:
    """Caída media de AUROC al permutar cada columna del test.

    Se permuta la columna ORIGINAL del DataFrame (antes del one-hot),
    de modo que la importancia es comparable entre LR, GAM y RF.
    """
    rng = np.random.default_rng(seed)
    auc_base = roc_auc_score(y_test, _proba1(model, X_test))
    out = {}
    for col in X_test.columns:
        drops = np.empty(n_perm)
        for k in range(n_perm):
            Xp = X_test.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops[k] = auc_base - roc_auc_score(y_test, _proba1(model, Xp))
        out[col] = float(np.mean(drops))
    return out


# ============================================================
# 7) SPLIT Y COMPOSICIÓN TEMPORAL
# ============================================================

def split_train_test(df: pd.DataFrame, y: np.ndarray,
                     seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split 80/20 estratificado por clase y agrupado por slope unit.

    StratifiedGroupKFold con 1/TEST_SIZE pliegues; el primer pliegue es
    el test. Si no está disponible (scikit-learn < 1.0), cae a
    GroupShuffleSplit (agrupado, sin estratificar) y lo registra.
    """
    if "su_uid" not in df.columns:
        logging.warning("  sin columna su_uid: split aleatorio estratificado "
                        "(riesgo de fuga por unidad repetida)")
        return train_test_split(np.arange(len(y)), test_size=CFG["TEST_SIZE"],
                                stratify=y, random_state=seed)
    grupos = df["su_uid"].to_numpy()
    n_folds = int(round(1.0 / CFG["TEST_SIZE"]))
    if StratifiedGroupKFold is not None:
        sgk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                   random_state=seed)
        idx_tr, idx_te = next(sgk.split(np.zeros(len(y)), y, groups=grupos))
    else:                                           # pragma: no cover
        logging.warning("  StratifiedGroupKFold no disponible: split "
                        "agrupado sin estratificar")
        gss = GroupShuffleSplit(n_splits=1, test_size=CFG["TEST_SIZE"],
                                random_state=seed)
        idx_tr, idx_te = next(gss.split(np.zeros(len(y)), y, groups=grupos))
    return idx_tr, idx_te


def temporal_composition(df: pd.DataFrame) -> pd.DataFrame:
    """Conteos por clase y año, mes y fase ENSO (diagnóstico del muestreo)."""
    t = pd.to_datetime(df[CFG["COL_FECHA"]])
    base = pd.DataFrame({"si_no": df["si_no"].astype(int).to_numpy(),
                         "anio": t.dt.year.to_numpy(),
                         "mes": t.dt.month.to_numpy(),
                         "ENSO": df["ENSO"].astype(str).to_numpy()})
    partes = []
    for var in ("anio", "mes", "ENSO"):
        c = base.groupby(["si_no", var]).size().rename("n").reset_index()
        c = c.rename(columns={var: "nivel"})
        c["variable"] = var
        partes.append(c[["variable", "nivel", "si_no", "n"]])
    return pd.concat(partes, ignore_index=True)


def _log_composicion(comp: pd.DataFrame) -> None:
    for var in ("anio", "mes", "ENSO"):
        sub = comp[comp["variable"] == var]
        piv = sub.pivot_table(index="nivel", columns="si_no", values="n",
                              aggfunc="sum", fill_value=0)
        piv = piv.rename(columns={0: "NO", 1: "SI"})
        logging.info("  composición por %s (SI/NO): %s", var,
                     {str(k): tuple(int(x) for x in v)
                      for k, v in piv[[c for c in ("SI", "NO") if c in piv]].iterrows()})


# ============================================================
# 8) BUCLE MONTE CARLO GENÉRICO
# ============================================================

# Rejilla común de FPR para interpolar las curvas ROC de todas las
# corridas. Sin ella no se pueden promediar (cada corrida produce la
# curva en puntos distintos) ni dibujar la banda de incertidumbre.
FPR_GRID = np.linspace(0.0, 1.0, 101)


def _preparar(df: pd.DataFrame, feat_cols: List[str],
              cat_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    df = df.dropna(subset=["si_no"] + feat_cols).reset_index(drop=True)
    y = df["si_no"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("falta una clase tras el filtrado")
    Xdf = df[feat_cols].copy()
    for c in cat_cols:
        Xdf[c] = Xdf[c].astype(str)
    return df, Xdf, y


def run_montecarlo(tag: str, build_dataset, num_cols: List[str],
                   cat_cols: List[str], n_mc: Optional[int] = None) -> None:
    """Bucle Monte Carlo común a los tres paquetes.

    Parameters
    ----------
    tag           : nombre del paquete ('set_A', 'set_B', 'set_C')
    build_dataset : callable(seed) -> DataFrame con si_no + features.
                    CADA PAQUETE define el suyo; es la única diferencia.
    num_cols, cat_cols : columnas numéricas y categóricas del modelo.

    Salidas en CFG['OUT_DIR']:
        {tag}_mc_metrics.csv        métricas por corrida y modelo
        {tag}_mc_thresholds.csv     cortes por TPR objetivo y Youden
        {tag}_mc_importance.csv     importancia por permutación
        {tag}_mc_roc.csv            curvas ROC interpoladas (para la figura)
        {tag}_mc_composicion.csv    conteos por clase y año, mes y ENSO
        {tag}_mc_muestras.csv.gz    observaciones de cada corrida (opcional)
        {tag}_mc_fallidas.csv       corridas que fallaron y por qué
    """
    n_mc = n_mc or CFG["N_MC"]
    feat_cols = num_cols + cat_cols

    rows_metrics, rows_thr, rows_imp, rows_roc = [], [], [], []
    rows_comp, rows_samples, fallidas = [], [], []

    for mc in range(n_mc):
        seed = CFG["BASE_SEED"] + mc
        logging.info("=== %s | MC %d/%d | seed=%d ===", tag, mc + 1, n_mc, seed)
        try:
            df, Xdf, y = _preparar(build_dataset(seed), feat_cols, cat_cols)
            n_si, n_no = int(y.sum()), int((y == 0).sum())
            logging.info("  observaciones: SI=%d | NO=%d (%.2f NO por SI)",
                         n_si, n_no, n_no / max(n_si, 1))

            idx_tr, idx_te = split_train_test(df, y, seed)
            logging.info("  split | SU train=%d | SU test=%d | SI test=%d de %d",
                         df["su_uid"].iloc[idx_tr].nunique() if "su_uid" in df else -1,
                         df["su_uid"].iloc[idx_te].nunique() if "su_uid" in df else -1,
                         int(y[idx_te].sum()), len(idx_te))

            comp = temporal_composition(df)
            _log_composicion(comp)
            comp.insert(0, "run_id", mc)
            rows_comp.append(comp)

            if CFG["SAVE_SAMPLES"]:
                keep = [c for c in ["su_uid", CFG["COL_FECHA"], "si_no",
                                    "Codigo_pluvio", "dist_pluv_m", "1d",
                                    "30d", f"{CFG['LTR_DAYS'] + 1}d", "ONI",
                                    *feat_cols] if c in df.columns]
                smp = df[list(dict.fromkeys(keep))].copy()
                smp.insert(0, "run_id", mc)
                smp["parte"] = "train"
                smp.loc[smp.index[idx_te], "parte"] = "test"
                rows_samples.append(smp)

            for name, model in make_models(num_cols, cat_cols, seed).items():
                fit_model(model, Xdf.iloc[idx_tr], y[idx_tr], seed)

                y_prob = _proba1(model, Xdf.iloc[idx_te])
                m = eval_metrics(y[idx_te], y_prob)
                rows_metrics.append({"run_id": mc, "model": name,
                                     "n": len(y), "n_si": n_si, "n_no": n_no,
                                     **m})

                for lev, info in thresholds_at_tpr(y[idx_te], y_prob).items():
                    rows_thr.append({"run_id": mc, "model": name,
                                     "thr_level": lev, **info})

                # Curva ROC interpolada en la rejilla común de FPR, para
                # poder promediar las corridas y dibujar la banda.
                fpr_r, tpr_r, _ = roc_curve(y[idx_te], y_prob)
                rows_roc.append(pd.DataFrame({
                    "run_id": mc, "model": name, "fpr": FPR_GRID,
                    "tpr": np.interp(FPR_GRID, fpr_r, tpr_r)}))

                imp = permutation_importance(model, Xdf.iloc[idx_te],
                                             y[idx_te], seed=seed)
                rows_imp.append({"run_id": mc, "model": name, **imp})

                if name == "LR":
                    logging.info("  LR referencias: %s", model.refs_)
                if name == "GAM":
                    logging.info("  GAM lambda=%.3g", model.best_lam)
                logging.info("  %-3s AUC=%.3f AP=%.3f Brier=%.3f",
                             name, m["auc"], m["ap"], m["brier"])
        except Exception as e:
            logging.exception("run %d falló: %s", mc, e)
            fallidas.append({"run_id": mc, "seed": seed, "error": repr(e)})

    out = CFG["OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows_metrics).to_csv(
        os.path.join(out, f"{tag}_mc_metrics.csv"), index=False)
    pd.DataFrame(rows_thr).to_csv(
        os.path.join(out, f"{tag}_mc_thresholds.csv"), index=False)
    pd.DataFrame(rows_imp).to_csv(
        os.path.join(out, f"{tag}_mc_importance.csv"), index=False)
    if rows_roc:
        pd.concat(rows_roc, ignore_index=True).to_csv(
            os.path.join(out, f"{tag}_mc_roc.csv"), index=False)
    if rows_comp:
        pd.concat(rows_comp, ignore_index=True).to_csv(
            os.path.join(out, f"{tag}_mc_composicion.csv"), index=False)
    if rows_samples:
        pd.concat(rows_samples, ignore_index=True).to_csv(
            os.path.join(out, f"{tag}_mc_muestras.csv.gz"), index=False,
            compression="gzip")
    pd.DataFrame(fallidas, columns=["run_id", "seed", "error"]).to_csv(
        os.path.join(out, f"{tag}_mc_fallidas.csv"), index=False)

    met = pd.DataFrame(rows_metrics)
    if not met.empty:
        resumen = (met.groupby("model")["auc"]
                   .agg(["median", "mean", "std", "count"]).round(4))
        logging.info("RESUMEN %s (AUROC):\n%s", tag, resumen.to_string())
    logging.info("Corridas completas: %d de %d", n_mc - len(fallidas), n_mc)
    logging.info("=== %s LISTO ===", tag)


# ============================================================
# 9) VALIDACIÓN CRUZADA ALEATORIA, TEMPORAL Y ESPACIAL
# ============================================================

def _su_key(serie: pd.Series) -> pd.Series:
    """Clave de texto para su_uid, estable aunque el tipo cambie (int/float)."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype("int64").astype(str)
    return serie.astype(str)


def _zone_labels(zona: pd.Series, xy: np.ndarray, col: str) -> np.ndarray:
    """Etiquetas de zona como texto ('1'...'5'), sin huecos.

    Los códigos numéricos enteros (1.0, 2.0, ...) pasan a '1', '2', ...
    Las slope units sin zona (bordes del raster de zonas) toman la de la
    slope unit con zona más cercana (centroides). Sin esto, astype(str)
    crearía una zona 'nan' que sería un pliegue más.
    """
    z = zona.copy()
    if pd.api.types.is_numeric_dtype(z):
        v = z.dropna().to_numpy(dtype=float)
        if len(v) and np.allclose(v, np.round(v)):
            z = z.round().astype("Int64")
    z = z.astype("string")
    falta = z.isna().to_numpy()
    etiquetas = z.to_numpy(dtype=object)
    if falta.all():
        raise ValueError(f"La columna '{col}' está vacía.")
    if falta.any():
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=1).fit(xy[~falta])
        _, idx = nn.kneighbors(xy[falta])
        etiquetas[falta] = etiquetas[~falta][idx[:, 0]]
        logging.warning("%d slope units sin '%s' (%.2f %%): toman la zona de "
                        "la slope unit vecina más cercana",
                        int(falta.sum()), col, 100.0 * falta.mean())
    return etiquetas.astype(str)


# Etiqueta de las slope units sin clase de suelo o de cobertura. Esas
# observaciones no forman un pliegue propio: quedan siempre en el
# entrenamiento (solo pasa en el paquete A, que no usa las estáticas).
SIN_CLASE = "__sin_clase__"


def _clase_cv(serie: pd.Series) -> np.ndarray:
    """Clase estática como texto para los esquemas soil y landcover."""
    v = serie.astype("string").str.strip()
    v = v.mask(v.isin(["", "nan", "None", "<NA>"]))
    return v.fillna(SIN_CLASE).to_numpy(dtype=object).astype(str)


def spatial_blocks(su_all: gpd.GeoDataFrame) -> pd.DataFrame:
    """Grupos fijos de cada slope unit para la validación cruzada.

    Se calculan UNA vez sobre TODAS las slope units, de modo que son los
    mismos en todas las corridas y en los tres paquetes.
      * block_km  : k-means con CV_KMEANS_K grupos sobre los centroides
                    (Steger et al., 2024).
      * zone      : la columna CV_ZONE_COL (por defecto 'zona_lluvia', las
                    zonas homogéneas de lluvia). Si se fija y no existe, se
                    detiene: cambiar en silencio el diseño de la CV haría
                    irreproducibles los resultados. Con CV_ZONE_COL = None,
                    CV_N_ZONES = 4 cuadrantes del valle (norte/sur a lo
                    largo del eje del valle x este/oeste).
      * landcover : la clase de cobertura (STATIC_CAT[0], 'cobertura').
      * soil      : el tipo de suelo (STATIC_CAT[1], 'suelos').
    Las dos últimas salen del gpkg y no de cada dataset, para que el
    paquete A (que no usa las estáticas) tenga los mismos pliegues.
    """
    unicas = su_all.drop_duplicates("su_uid").copy()
    cent = unicas.geometry.centroid
    xy = np.column_stack([cent.x.to_numpy(), cent.y.to_numpy()])

    km = KMeans(n_clusters=CFG["CV_KMEANS_K"], n_init=10,
                random_state=CFG["BASE_SEED"]).fit(xy)
    out = pd.DataFrame({"su_uid": unicas["su_uid"].to_numpy(),
                        "x": xy[:, 0], "y": xy[:, 1],
                        "block_km": km.labels_.astype(int)})

    col = CFG["CV_ZONE_COL"]
    if col:
        if col not in unicas.columns:
            raise KeyError(
                f"CV_ZONE_COL = '{col}' no está en el gpkg. Columnas "
                f"disponibles: {sorted(unicas.columns.tolist())}. Usa "
                "CV_ZONE_COL = None para los 4 cuadrantes del valle.")
        out["zone"] = _zone_labels(unicas[col], xy, col)
        logging.info("Zonas de la CV tomadas de la columna '%s'", col)
    else:
        if CFG["CV_N_ZONES"] != 4:
            logging.warning("CV_N_ZONES=%s: sin CV_ZONE_COL solo se "
                            "construyen 4 cuadrantes", CFG["CV_N_ZONES"])
        c = xy - xy.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        eje = vt[0] if vt[0][1] >= 0 else -vt[0]      # a lo largo del valle, hacia el norte
        perp = np.array([eje[1], -eje[0]])            # perpendicular, hacia el este
        u, v = c @ eje, c @ perp
        ns = np.where(u >= np.median(u), "N", "S")
        eo = np.where(v >= np.median(v), "E", "W")
        out["zone"] = np.char.add(np.char.add(ns, "-"), eo)
        logging.info("Zonas de la CV: 4 cuadrantes del valle (N/S x E/W)")

    col_cob, col_sue = CFG["STATIC_CAT"][0], CFG["STATIC_CAT"][1]
    out["landcover"] = _clase_cv(unicas[col_cob])
    out["soil"] = _clase_cv(unicas[col_sue])

    logging.info("Bloques k-means: %s",
                 out["block_km"].value_counts().sort_index().to_dict())
    logging.info("Zonas: %s", out["zone"].value_counts().sort_index().to_dict())
    logging.info("Coberturas (%s): %s", col_cob,
                 out["landcover"].value_counts().to_dict())
    logging.info("Suelos (%s): %s", col_sue, out["soil"].value_counts().to_dict())
    return out


def cv_fold_labels(df: pd.DataFrame, y: np.ndarray, scheme: str,
                   seed: int) -> np.ndarray:
    """Etiqueta de pliegue de cada observación según el esquema."""
    t = pd.to_datetime(df[CFG["COL_FECHA"]])
    if scheme == "random":
        lab = np.full(len(y), -1, dtype=int)
        n = CFG["CV_RANDOM_FOLDS"]
        if StratifiedGroupKFold is not None and "su_uid" in df.columns:
            spl = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
            it = spl.split(np.zeros(len(y)), y, groups=df["su_uid"].to_numpy())
        else:                                       # pragma: no cover
            from sklearn.model_selection import StratifiedKFold
            spl = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
            it = spl.split(np.zeros(len(y)), y)
        for k, (_, te) in enumerate(it):
            lab[te] = k
        return lab
    if scheme == "year":
        return t.dt.year.to_numpy()
    if scheme == "month":
        return t.dt.month.to_numpy()
    if scheme == "kmeans":
        return df["block_km"].to_numpy()
    if scheme == "zones":
        return df["zone"].astype(str).to_numpy()
    if scheme == "landcover":
        return df["landcover"].astype(str).to_numpy()
    if scheme == "soil":
        return df["soil"].astype(str).to_numpy()
    raise ValueError(f"Esquema de CV desconocido: {scheme}")


def _proba_marginal(model, X_tr: pd.DataFrame, X_te: pd.DataFrame,
                    cat_cols: List[str]) -> Tuple[np.ndarray, int]:
    """Probabilidad en el pliegue de prueba con las clases no vistas
    marginalizadas (DECISIONES, 9).

    Si alguna variable categórica del pliegue tiene clases ausentes del
    entrenamiento, esas filas se predicen con cada clase vista y las
    probabilidades se promedian con el peso de la frecuencia de cada clase
    en el entrenamiento. El modelo no sabe nada de la clase nueva, así que
    usa su respuesta media; y los tres modelos la tratan igual.

    En un pliegue donde todas las filas comparten la clase nueva, el
    promedio es monótono en el predictor lineal de LR y GAM: el AUROC del
    pliegue no cambia; sí cambia, y con razón, el AUROC fuera de pliegue.

    Returns
    -------
    p : probabilidades del pliegue
    n_nuevas : filas con al menos una clase no vista
    """
    p = _proba1(model, X_te).astype(float)
    nuevas = np.zeros(len(X_te), dtype=bool)
    vistas, cols = {}, []
    for c in cat_cols:
        vistas[c] = set(X_tr[c].astype(str).unique())
        m = ~X_te[c].astype(str).isin(vistas[c]).to_numpy()
        if m.any():
            cols.append(c)
            nuevas |= m
    if not cols:
        return p, 0

    import itertools
    sub = X_te.iloc[np.flatnonzero(nuevas)].copy()
    freqs = [X_tr[c].astype(str).value_counts(normalize=True) for c in cols]
    acum = np.zeros(len(sub))
    for combo in itertools.product(*[list(f.items()) for f in freqs]):
        Xc, w = sub.copy(), 1.0
        for c, (nivel, fr) in zip(cols, combo):
            reemplazar = ~Xc[c].astype(str).isin(vistas[c])
            Xc.loc[reemplazar, c] = nivel
            w *= float(fr)
        acum += w * _proba1(model, Xc)
    p[nuevas] = acum
    return p, int(nuevas.sum())


def run_crossval(tag: str, build_dataset, num_cols: List[str],
                 cat_cols: List[str], su_all: gpd.GeoDataFrame,
                 n_runs: Optional[int] = None,
                 schemes: Optional[Sequence[str]] = None) -> None:
    """Validación cruzada aleatoria, temporal, espacial y por tipo de terreno.

    Para cada uno de los n_runs datasets Monte Carlo (las mismas semillas
    que run_montecarlo) y cada esquema de CV_SCHEMES, se deja fuera cada
    pliegue, se ajustan LR, GAM y RF con el resto y se evalúa en el
    pliegue apartado.

    Salidas en CFG['OUT_DIR']:
        {tag}_cv_folds.csv   una fila por corrida, esquema, pliegue y modelo:
                             n, n_si, n_no, n_clase_nueva (filas con una
                             clase no vista, marginalizada), AUROC, AP y
                             Brier (AUROC y AP quedan NaN si el pliegue
                             tiene una sola clase)
        {tag}_cv_pooled.csv  AUROC, AP y Brier de las predicciones fuera de
                             pliegue juntas, por corrida, esquema y modelo
        {tag}_cv_bloques.csv centroide y número de slope units de cada
                             bloque k-means, zona, cobertura y suelo
    """
    n_runs = n_runs or CFG["CV_N_RUNS"]
    schemes = tuple(schemes or CFG["CV_SCHEMES"])
    feat_cols = num_cols + cat_cols
    out = CFG["OUT_DIR"]
    os.makedirs(out, exist_ok=True)

    bloques = spatial_blocks(su_all)
    resumenes = []
    for col, tipo in (("block_km", "kmeans"), ("zone", "zona"),
                      ("landcover", "cobertura"), ("soil", "suelo")):
        resumenes.append(
            bloques.groupby(col)
            .agg(x=("x", "mean"), y=("y", "mean"), n_su=("su_uid", "size"))
            .reset_index().assign(tipo=tipo)
            .rename(columns={col: "bloque"}).astype({"bloque": str}))
    pd.concat(resumenes, ignore_index=True).to_csv(
        os.path.join(out, f"{tag}_cv_bloques.csv"), index=False)
    cols_cv = ["block_km", "zone", "landcover", "soil"]
    mapa_b = bloques.assign(_su_key=_su_key(bloques["su_uid"]))
    mapa_b = mapa_b.set_index("_su_key")[cols_cv]

    rows_fold, rows_pool = [], []
    for run in range(n_runs):
        seed = CFG["BASE_SEED"] + run
        logging.info("=== %s | CV corrida %d/%d | seed=%d ===",
                     tag, run + 1, n_runs, seed)
        try:
            df, Xdf, y = _preparar(build_dataset(seed), feat_cols, cat_cols)
            df = (df.drop(columns=[c for c in cols_cv if c in df.columns])
                  .assign(_su_key=_su_key(df["su_uid"])).join(mapa_b, on="_su_key"))
            if df[cols_cv].isna().any().any():
                raise ValueError("observaciones sin bloque espacial (su_uid)")
        except Exception as e:
            logging.exception("CV corrida %d falló al construir el dataset: %s",
                              run, e)
            continue

        for scheme in schemes:
            lab = cv_fold_labels(df, y, scheme, seed)
            n_si_fold = pd.Series(y).groupby(lab).sum()
            n_si_fold = n_si_fold[n_si_fold.index.astype(str) != SIN_CLASE]
            chicos = n_si_fold[(n_si_fold > 0) & (n_si_fold < CFG["CV_MIN_SI_FOLD"])]
            if len(chicos):
                logging.warning("  %-6s | pliegues con < %d presencias (AUROC "
                                "inestable): %s", scheme, CFG["CV_MIN_SI_FOLD"],
                                {str(k): int(v) for k, v in chicos.items()})
            oof = {name: np.full(len(y), np.nan) for name in ("LR", "GAM", "RF")}
            n_nuevas_esq = 0
            sin_clase = np.asarray(lab).astype(str) == SIN_CLASE
            if sin_clase.any():
                logging.info("  %-9s | %d observaciones sin clase: quedan "
                             "siempre en el entrenamiento", scheme,
                             int(sin_clase.sum()))
            for fold in pd.unique(lab):
                if str(fold) == SIN_CLASE:
                    continue
                te = lab == fold
                tr = ~te
                n_si_te, n_no_te = int(y[te].sum()), int((y[te] == 0).sum())
                if len(np.unique(y[tr])) < 2:
                    logging.warning("  %s pliegue %s: entrenamiento con una "
                                    "sola clase, se omite", scheme, fold)
                    continue
                modelos = make_models(num_cols, cat_cols, seed)
                for name, model in modelos.items():
                    try:
                        fit_model(model, Xdf[tr], y[tr], seed)
                        p, n_nuevas = _proba_marginal(model, Xdf[tr], Xdf[te],
                                                      cat_cols)
                    except Exception as e:
                        logging.exception("  %s pliegue %s %s falló: %s",
                                          scheme, fold, name, e)
                        continue
                    oof[name][te] = p
                    if name == "GAM":
                        n_nuevas_esq += n_nuevas
                    dos_clases = n_si_te > 0 and n_no_te > 0
                    rows_fold.append({
                        "run_id": run, "scheme": scheme, "fold": str(fold),
                        "model": name, "n": int(te.sum()),
                        "n_si": n_si_te, "n_no": n_no_te,
                        "n_clase_nueva": n_nuevas,
                        "auc": float(roc_auc_score(y[te], p)) if dos_clases else np.nan,
                        "ap": float(average_precision_score(y[te], p)) if dos_clases else np.nan,
                        "brier": float(brier_score_loss(y[te], p)),
                    })
            if n_nuevas_esq:
                logging.info("  %-9s | %d predicciones con una clase no vista "
                             "en el entrenamiento (marginalizadas)", scheme,
                             n_nuevas_esq)
            for name, p in oof.items():
                ok = ~np.isnan(p)
                if ok.sum() == 0 or len(np.unique(y[ok])) < 2:
                    continue
                rows_pool.append({
                    "run_id": run, "scheme": scheme, "model": name,
                    "n": int(ok.sum()),
                    "auc": float(roc_auc_score(y[ok], p[ok])),
                    "ap": float(average_precision_score(y[ok], p[ok])),
                    "brier": float(brier_score_loss(y[ok], p[ok])),
                })
            sub = pd.DataFrame([r for r in rows_fold
                                if r["run_id"] == run and r["scheme"] == scheme])
            if not sub.empty:
                med = sub.groupby("model")["auc"].median().round(3).to_dict()
                n_una = int(sub.drop_duplicates("fold")["auc"].isna().sum())
                logging.info("  %-6s | AUROC mediana por pliegue: %s | "
                             "pliegues con una sola clase: %d", scheme, med, n_una)

        # se guarda tras cada corrida para no perder lo avanzado
        pd.DataFrame(rows_fold).to_csv(
            os.path.join(out, f"{tag}_cv_folds.csv"), index=False)
        pd.DataFrame(rows_pool).to_csv(
            os.path.join(out, f"{tag}_cv_pooled.csv"), index=False)

    folds = pd.DataFrame(rows_fold)
    if not folds.empty:
        tabla = (folds.groupby(["scheme", "model"])["auc"]
                 .agg(["median", "mean", "min", "max", "count"]).round(3))
        logging.info("RESUMEN CV %s (AUROC por pliegue):\n%s", tag,
                     tabla.to_string())
    pool = pd.DataFrame(rows_pool)
    if not pool.empty:
        tabla = (pool.groupby(["scheme", "model"])["auc"]
                 .agg(["median", "mean", "std"]).round(3))
        logging.info("RESUMEN CV %s (AUROC pooled):\n%s", tag, tabla.to_string())
    logging.info("=== %s CV LISTO ===", tag)
