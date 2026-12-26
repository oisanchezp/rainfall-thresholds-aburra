"""
validacion_eventos_cap5.py
==========================

Validación de los mapas dinámicos del Capítulo 5 con los deslizamientos de
2025, posteriores al corte del hold-out (HOLDOUT_START, 1 abr 2025). Sigue
el esquema del final del Capítulo 6: la slope unit (SU) es la unidad de
conteo y una SU cuenta como "alertada" si llegó al nivel pedido en alguna
hora antes del reporte. Responde dos preguntas:

  1. CONTEO POR NIVEL. ¿En qué nivel estaba cada deslizamiento? Se da el
     nivel de su SU a la hora del reporte y el máximo que alcanzó antes.
  2. ANTICIPACIÓN. ¿Cuántas horas antes del reporte llegó su SU a Medium,
     High y Very high por primera vez? La hora de falla no se conoce: el
     reporte es posterior a la falla, así que es una COTA SUPERIOR de la
     anticipación real.

VENTANA DE CADA EVENTO
----------------------
Desde 24 h antes del primer reporte (HORAS_PREVIAS), o desde el inicio de
la secuencia de los mapas si es anterior, hasta el último reporte (o el
fin de la secuencia si es posterior). Una SU con deslizamiento se evalúa
hasta la hora de SU reporte; las demás, hasta el último reporte del
evento. Diferencia con el Cap. 6: allí se contaba la secuencia completa,
que termina 0-3 h después del reporte.

MOTOR
-----
El de mapas_evento_cap5.py, sin cambios:
  - GAM de la corrida representativa del paquete C;
  - cortes medianos P*(TPR95/85/70);
  - lluvia del pluviómetro más cercano entre los que tienen serie en la
    ventana (R1, R30 y R31, con cobertura >= MIN_COV);
  - filtro de exposición UMBRAL_1D / UMBRAL_30D;
  - fase ENSO del día.
Aquí está vectorizado (todas las horas de un día a la vez). Al inicio se
compara con evaluar_valle() en las horas de la secuencia del primer
evento: si algún nivel difiere, el script se detiene.

SALIDAS (en OUT_DIR de mapas_evento_cap5, es decir, results/maps/)
------------------------------------------------------------------
  validacion_<evento>_deslizamientos.csv   un renglón por deslizamiento
  validacion_<evento>_su.csv               un renglón por slope unit
  validacion_eventos_niveles.csv           deslizamientos y valle por nivel
  validacion_eventos_contingencia.csv      aciertos, omisiones y falsas
                                           alarmas por evento y nivel
  validacion_cap5.log

USO (en la carpeta de mc_common.py y mapas_evento_cap5.py)
----------------------------------------------------------
  python validacion_eventos_cap5.py                              # los dos eventos
  python validacion_eventos_cap5.py --eventos altavista,olivares

Correr DESPUÉS de plot_thresholds.ipynb (o de mapas_evento_cap5.py), para
usar el mismo GAM en caché.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd

import mapas_evento_cap5 as M
from mc_common import CFG, _proba1, _su_key, asignar_su_uid

# ============================================================
# CONFIGURACIÓN
# ============================================================

EVENTOS_VALIDAR = ["altavista", "olivares"]   # los dos eventos del artículo
HORAS_PREVIAS   = 24        # horas antes del primer reporte que se evalúan
LOTE_FILAS      = 250_000   # filas por llamada al GAM
VERIFICAR       = True      # compara el motor con evaluar_valle() al inicio

NIVELES = {-1: "Not evaluated", 0: "Low", 1: "Medium", 2: "High", 3: "Very high"}
UMBRALES = {1: "medium", 2: "high", 3: "very_high"}    # nivel >= L


def _log(msg: str) -> None:
    print(msg)
    logging.info(msg)


# ============================================================
# MOTOR VECTORIZADO
# ============================================================

class Motor:
    """Nivel de alerta por slope unit y hora: -1 no evaluable, 0 Low,
    1 Medium, 2 High, 3 Very high. Mismas reglas que evaluar_valle()."""

    def __init__(self):
        su = gpd.read_file(CFG["PATH_SU_GPKG"], layer=CFG["LAYER"])
        if su.crs is None:
            raise ValueError("El gpkg no tiene CRS.")
        su = asignar_su_uid(su, avisar=False)
        su = su.drop_duplicates(subset="su_uid").reset_index(drop=True)
        su = su.to_crs(M.CRS_METRICO) if su.crs.is_geographic else su.copy()
        _log(f"Slope units: {len(su)}")

        if M.METODO_LLUVIA != "vecino":
            raise NotImplementedError(
                "Este script reproduce el motor con METODO_LLUVIA = 'vecino' "
                "(la lluvia del entrenamiento).")

        self.gam = M.ajustar_o_cargar_gam()
        self.cortes = M.leer_cortes()
        self.su = M.marcar_evaluables(su, self.gam)
        self.n_su = len(self.su)
        self.key = _su_key(self.su["su_uid"]).to_numpy()
        self.cent = gpd.GeoDataFrame(geometry=self.su.geometry.centroid,
                                     crs=self.su.crs)

        # estáticas como arrays (solo se leen en las SU evaluables)
        self.evaluable = self.su["evaluable"].to_numpy(bool)
        self.slope = pd.to_numeric(self.su["slope_mean"], errors="coerce").to_numpy(float)
        self.curva = pd.to_numeric(self.su["curva_mean"], errors="coerce").to_numpy(float)
        self.cob = self.su["cobertura"].astype(str).to_numpy()
        self.sue = self.su["suelos"].astype(str).to_numpy()

        # pluviómetros: todas las series, una sola vez
        pl = pd.read_csv(M.PLUV_META)
        gpl = gpd.GeoDataFrame(
            pl, geometry=gpd.points_from_xy(pl["Longitude"], pl["Latitude"]),
            crs="EPSG:4326").to_crs(self.su.crs)
        gpl["Codigo"] = gpl["Codigo"].astype(int)
        self.series: Dict[int, pd.Series] = {}
        for cod in gpl["Codigo"].unique():
            cs = M.load_hourly_cumsum(int(cod))      # llena M._CV
            if cs is not None and not cs.empty:
                self.series[int(cod)] = cs
        self.gpl = gpl[gpl["Codigo"].isin(self.series)].copy()
        _log(f"Pluviómetros con serie: {len(self.series)}")
        self._asig: Dict[Tuple[int, ...], np.ndarray] = {}

        # ONI -> fase ENSO, como en preparar()
        oni = pd.read_csv(M.ONI_PATH, parse_dates=["date"])
        oni["ENSO"] = (oni["ENSO"].astype(str).str.strip()
                       .replace({"Neutral": "Neutro"}))
        oni = oni.set_index(oni["date"].dt.normalize())["ENSO"]
        self.oni = oni[~oni.index.duplicated()]

    # ------------------------------------------------------------------
    def asignar(self, t0, t1) -> Tuple[Optional[np.ndarray], Tuple[int, ...]]:
        """Pluviómetro más cercano a cada SU entre los que tienen serie de
        t0 - 31 d a t1: el criterio de preparar() en mapas_evento_cap5."""
        ini = pd.Timestamp(t0) - pd.Timedelta(days=31)
        fin = pd.Timestamp(t1)
        ok = tuple(sorted(c for c, cs in self.series.items()
                          if cs.index[0] <= ini and cs.index[-1] >= fin))
        if not ok:
            return None, ok
        if ok not in self._asig:
            g = self.gpl[self.gpl["Codigo"].isin(ok)]
            j = gpd.sjoin_nearest(self.cent, g[["Codigo", "geometry"]],
                                  how="left", distance_col="dist_pluv")
            j = j[~j.index.duplicated(keep="first")]
            self._asig[ok] = j["Codigo"].astype(int).to_numpy()
        return self._asig[ok], ok

    # ------------------------------------------------------------------
    def _lluvia(self, horas: pd.DatetimeIndex,
                codigos: Tuple[int, ...]) -> Dict[int, np.ndarray]:
        """Acumulados de 24 h, 30 d y LTR_DAYS + 1 d por hora y pluviómetro
        (n_horas x n_pluviómetros). Mismo cálculo que M.acumulado()."""
        ventanas = (24, 30 * 24, (CFG["LTR_DAYS"] + 1) * 24)
        out = {h: np.full((len(horas), len(codigos)), np.nan) for h in ventanas}
        for j, cod in enumerate(codigos):
            cs = self.series[cod]
            cv = M._CV[int(cod)]
            pos = cs.index.get_indexer(horas)          # -1 fuera de la serie
            val = cs.to_numpy()
            cob = cv.to_numpy()
            for h in ventanas:
                ok = (pos >= 0) & (pos - h >= 0)
                p = pos[ok]
                tot = (val[p] - val[p - h]).astype(float)
                horas_ok = cob[p] - cob[p - h]
                r = np.full(len(horas), np.nan)
                r[ok] = np.where(horas_ok >= CFG["MIN_COV"] * h, tot, np.nan)
                out[h][:, j] = r
        return out

    def _enso(self, t: pd.Timestamp) -> str:
        e = self.oni.get(pd.Timestamp(t).normalize(), None)
        if e is None:
            raise ValueError(f"Sin fase ENSO para {t:%Y-%m-%d} en {M.ONI_PATH}")
        return str(e)

    # ------------------------------------------------------------------
    def niveles(self, horas: pd.DatetimeIndex, cod_su: np.ndarray,
                codigos: Tuple[int, ...]):
        """Devuelve (niv, activa, R1), arrays de n_horas x n_su.

        niv    : int8, nivel de alerta (-1 no evaluable)
        activa : la SU pasó el filtro de exposición en esa hora
        R1     : lluvia de 24 h asignada (mm)
        """
        R = self._lluvia(horas, codigos)
        col = np.searchsorted(np.asarray(codigos), cod_su)
        k31 = (CFG["LTR_DAYS"] + 1) * 24
        R1, R30, R31 = R[24][:, col], R[30 * 24][:, col], R[k31][:, col]

        con_lluvia = ~(np.isnan(R1) | np.isnan(R30) | np.isnan(R31))
        evaluada = self.evaluable[None, :] & con_lluvia
        with np.errstate(invalid="ignore"):
            activa = (evaluada & (R1 > CFG["UMBRAL_1D"])
                      & (R30 > CFG["UMBRAL_30D"]))
        niv = np.where(evaluada, 0, M.NO_EVALUABLE).astype(np.int8)

        hi, si = np.nonzero(activa)
        if len(hi):
            enso_h = np.array([self._enso(t) for t in horas], dtype=object)
            p = np.empty(len(hi))
            for a in range(0, len(hi), LOTE_FILAS):
                h_, s_ = hi[a:a + LOTE_FILAS], si[a:a + LOTE_FILAS]
                r1 = R1[h_, s_]
                grid = pd.DataFrame({
                    "T": r1,
                    "P": np.clip(R31[h_, s_] - r1, 0, None),
                    "slope_mean": self.slope[s_],
                    "curva_mean": self.curva[s_],
                    "cobertura": self.cob[s_],
                    "suelos": self.sue[s_],
                    "ENSO": enso_h[h_],
                })
                malas = grid[M.FEAT].isna().sum()
                if malas.any():
                    raise ValueError(f"NaN en el grid: {malas[malas > 0].to_dict()}")
                p[a:a + LOTE_FILAS] = _proba1(self.gam, grid[M.FEAT])
            n = np.zeros(len(p), dtype=np.int8)
            n[p >= self.cortes[0]] = 1
            n[p >= self.cortes[1]] = 2
            n[p >= self.cortes[2]] = 3
            niv[hi, si] = n
        return niv, activa, R1


def verificar_motor(motor: Motor, tag: str) -> None:
    """Compara el motor vectorizado con M.evaluar_valle() hora a hora en la
    secuencia de un evento. Si algún nivel difiere, se detiene."""
    cfg = M.EVENTOS[tag]
    horas = pd.date_range(cfg["frame_start"], cfg["frame_end"], freq="h")
    cod_su, codigos = motor.asignar(cfg["frame_start"], cfg["frame_end"])
    if cod_su is None:
        raise RuntimeError(f"Ningún pluviómetro cubre la secuencia de {tag}")
    niv, _, _ = motor.niveles(horas, cod_su, codigos)

    su_ref = motor.su.assign(Codigo_pluvio=cod_su)
    cache = {c: motor.series[c] for c in codigos}
    oni_ref = motor.oni
    difs = 0
    for i, ts in enumerate(horas):
        ref, _, _ = M.evaluar_valle(ts, su_ref, motor.gam, motor.cortes,
                                    cache, oni_ref)
        difs += int((ref.to_numpy() != niv[i]).sum())
    if difs:
        raise RuntimeError(
            f"El motor vectorizado difiere de evaluar_valle() en {difs} "
            f"celdas SU-hora ({tag}). No uses estas cifras; revisa el script.")
    _log(f"Verificación del motor ({tag}, {len(horas)} horas x {motor.n_su} SU): "
         "niveles idénticos a evaluar_valle().")


# ============================================================
# 1) EVENTOS
# ============================================================

def _deslizamientos_evento(motor: Motor, csv: str) -> pd.DataFrame:
    """Puntos del evento con su slope unit (índice en motor.su)."""
    ev = pd.read_csv(csv, parse_dates=["fecha_hora"])
    ev = ev.dropna(subset=["fecha_hora", "lon", "lat"]).reset_index(drop=True)
    pts = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["lon"], ev["lat"]),
                           crs="EPSG:4326").to_crs(motor.su.crs)
    poli = motor.su[["geometry"]].reset_index().rename(columns={"index": "i_su"})
    j = gpd.sjoin(pts, poli, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    ev["i_su"] = j["i_su"].reindex(ev.index).to_numpy()
    ev["t_rep"] = ev["fecha_hora"].dt.floor("h")
    return ev


def _primera_hora(serie: np.ndarray, horas: pd.DatetimeIndex, nivel: int):
    """Primera hora con nivel >= `nivel` (None si no llega)."""
    k = np.flatnonzero(serie >= nivel)
    return horas[k[0]] if len(k) else None


def validar_evento(motor: Motor, tag: str):
    cfg = M.EVENTOS[tag]
    nombre = cfg["nombre"]
    ev = _deslizamientos_evento(motor, cfg["csv"])
    fuera = int(ev["i_su"].isna().sum())

    t_ini = min(cfg["frame_start"],
                ev["t_rep"].min() - pd.Timedelta(hours=HORAS_PREVIAS))
    t_fin = max(cfg["frame_end"], ev["t_rep"].max())
    horas = pd.date_range(t_ini, t_fin, freq="h")
    # mismo conjunto de pluviómetros que los mapas del evento
    cod_su, codigos = motor.asignar(cfg["frame_start"], cfg["frame_end"])
    if cod_su is None:
        raise RuntimeError(f"Ningún pluviómetro cubre la secuencia de {tag}")
    niv, activa, R1 = motor.niveles(horas, cod_su, codigos)

    # --- un renglón por deslizamiento ----------------------------------
    filas = []
    for k, r in ev.iterrows():
        f = {"evento": tag, "id": k, "fecha_hora": r["fecha_hora"],
             "lon": r["lon"], "lat": r["lat"],
             "en_dominio": pd.notna(r["i_su"])}
        if pd.isna(r["i_su"]):
            filas.append(f)
            continue
        i = int(r["i_su"])
        hasta = horas <= r["t_rep"]
        serie = niv[hasta, i]
        f["su_uid"] = motor.su["su_uid"].iloc[i]
        f["Codigo_pluvio"] = int(cod_su[i])
        f["nivel_max"] = int(serie.max()) if len(serie) else M.NO_EVALUABLE
        en_rep = np.flatnonzero(horas == r["t_rep"])
        f["nivel_reporte"] = int(niv[en_rep[0], i]) if len(en_rep) else np.nan
        f["R1_reporte_mm"] = float(R1[en_rep[0], i]) if len(en_rep) else np.nan
        for L, etq in UMBRALES.items():
            t_L = _primera_hora(serie, horas[hasta], L)
            f[f"primera_hora_{etq}"] = t_L
            f[f"anticipacion_h_{etq}"] = (
                (r["t_rep"] - t_L) / pd.Timedelta(hours=1) if t_L is not None else np.nan)
            # si ya estaba en el nivel al inicio de la ventana, la
            # anticipación real puede ser mayor: queda censurada
            f[f"censurada_{etq}"] = bool(t_L is not None and t_L == horas[0])
        filas.append(f)
    tab_ev = pd.DataFrame(filas)

    # --- un renglón por slope unit -------------------------------------
    # Cada SU se evalúa hasta su primer reporte; las que no tienen
    # deslizamientos, hasta el último reporte del evento.
    i_desl = ev.dropna(subset=["i_su"]).groupby("i_su")["t_rep"].min()
    n_desl = ev.dropna(subset=["i_su"]).groupby("i_su").size()
    t_corte = np.full(motor.n_su, ev["t_rep"].max().to_datetime64(),
                      dtype="datetime64[ns]")
    t_corte[i_desl.index.astype(int)] = i_desl.to_numpy(dtype="datetime64[ns]")
    hasta = horas.to_numpy()[:, None] <= t_corte[None, :]
    niv_hasta = np.where(hasta, niv, M.NO_EVALUABLE)
    nivel_max = niv_hasta.max(axis=0)
    secuencia = ((horas >= cfg["frame_start"]) & (horas <= cfg["frame_end"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # SU sin lluvia
        r1_max = np.nanmax(np.where(hasta, R1, np.nan), axis=0)
    tab_su = pd.DataFrame({
        "su_uid": motor.su["su_uid"].to_numpy(),
        "Codigo_pluvio": cod_su,
        "n_desl": n_desl.reindex(range(motor.n_su)).fillna(0).astype(int).to_numpy(),
        "nivel_max": nivel_max,
        "nivel_max_secuencia": niv[secuencia].max(axis=0),
        "R1_max_mm": r1_max,
    })
    for L, etq in UMBRALES.items():
        llega = niv_hasta >= L
        k = np.where(llega.any(axis=0), llega.argmax(axis=0), -1)
        tab_su[f"primera_hora_{etq}"] = pd.Series(
            np.where(k >= 0, horas.to_numpy()[np.maximum(k, 0)],
                     np.datetime64("NaT")))

    # --- tablas resumen --------------------------------------------------
    ok = tab_ev[tab_ev["en_dominio"]] if len(tab_ev) else tab_ev
    su_d = tab_su[tab_su["n_desl"] > 0]
    filas_n = []
    for L, nom in NIVELES.items():
        filas_n.append({
            "evento": tag, "nivel": nom,
            "desl_hora_reporte": int((ok["nivel_reporte"] == L).sum()),
            "desl_max_antes_reporte": int((ok["nivel_max"] == L).sum()),
            "su_desl_max": int((su_d["nivel_max"] == L).sum()),
            "su_valle_max": int((tab_su["nivel_max"] == L).sum()),
        })
    niveles = pd.DataFrame(filas_n)
    for c, tot in (("desl_hora_reporte", len(ok)), ("desl_max_antes_reporte", len(ok)),
                   ("su_desl_max", len(su_d)), ("su_valle_max", motor.n_su)):
        niveles[f"pct_{c}"] = (100 * niveles[c] / max(tot, 1)).round(1)

    filas_c = []
    evaluadas = tab_su["nivel_max"] >= 0
    for L, etq in UMBRALES.items():
        alertada = tab_su["nivel_max"] >= L
        d = tab_su["n_desl"] > 0
        H = int((alertada & d).sum())
        Mi = int((~alertada & d & evaluadas).sum())
        FA = int((alertada & ~d).sum())
        CN = int((~alertada & ~d & evaluadas).sum())
        lead = (ok.loc[ok["nivel_max"] >= L, f"anticipacion_h_{etq}"]
                if len(ok) else pd.Series(dtype=float))
        lead_su = []
        for i_su, t_r in i_desl.items():
            t_L = tab_su.loc[int(i_su), f"primera_hora_{etq}"]
            if pd.notna(t_L):
                lead_su.append((t_r - t_L) / pd.Timedelta(hours=1))
        recall = H / (H + Mi) if H + Mi else np.nan
        far = FA / (FA + CN) if FA + CN else np.nan
        filas_c.append({
            "evento": tag, "alertada": f">= {NIVELES[L]}",
            "aciertos": H, "omisiones": Mi, "falsas_alarmas": FA,
            "negativos_correctos": CN,
            "su_desl_no_evaluadas": int((d & ~evaluadas).sum()),
            "recall": recall, "far": far,
            "hk": recall - far if pd.notna(recall) and pd.notna(far) else np.nan,
            "ppv": H / (H + FA) if H + FA else np.nan,
            "su_alertadas": int(alertada.sum()),
            "pct_valle_alertado": round(100 * alertada.sum() / motor.n_su, 2),
            "desl_en_su_alertadas": int(ok["nivel_max"].ge(L).sum()) if len(ok) else 0,
            "anticipacion_su_min_h": float(np.min(lead_su)) if lead_su else np.nan,
            "anticipacion_su_mediana_h": float(np.median(lead_su)) if lead_su else np.nan,
            "anticipacion_su_max_h": float(np.max(lead_su)) if lead_su else np.nan,
            "anticipacion_desl_mediana_h": float(lead.median()) if len(lead) else np.nan,
        })
    conting = pd.DataFrame(filas_c)

    os.makedirs(M.OUT_DIR, exist_ok=True)
    tab_ev.to_csv(os.path.join(M.OUT_DIR, f"validacion_{tag}_deslizamientos.csv"),
                  index=False)
    tab_su.to_csv(os.path.join(M.OUT_DIR, f"validacion_{tag}_su.csv"), index=False)

    # --- consola -----------------------------------------------------------
    reportes = ev.groupby("t_rep").size()
    _log("")
    _log(f"=== {nombre} | ventana {horas[0]:%d %b %H:%M} -> {horas[-1]:%d %b %H:%M} "
         f"({len(horas)} h) ===")
    _log("Reportes: " + ", ".join(f"{t:%d %b %H:%M} ({n})" for t, n in reportes.items()))
    _log(f"Deslizamientos: {len(ev)} en {len(su_d)} SU; fuera del dominio de SU: {fuera}")
    _log(f"Pluviómetros usados: {len(codigos)}")
    _log("Nivel de cada deslizamiento   [hora del reporte | máximo antes del reporte]"
         "   y SU con deslizamiento (máximo)")
    for _, r in niveles.iterrows():
        _log(f"   {r['nivel']:<14} {r['desl_hora_reporte']:>5} ({r['pct_desl_hora_reporte']:5.1f} %)"
             f" | {r['desl_max_antes_reporte']:>5} ({r['pct_desl_max_antes_reporte']:5.1f} %)"
             f"   SU {r['su_desl_max']:>4} ({r['pct_su_desl_max']:5.1f} %)"
             f"   valle {r['su_valle_max']:>6} ({r['pct_su_valle_max']:5.1f} %)")
    _log("Contingencia por SU (alertada = nivel máximo antes del reporte >= nivel):")
    for _, r in conting.iterrows():
        _log(f"   {r['alertada']:<13} aciertos {r['aciertos']:>4} | omisiones {r['omisiones']:>4} | "
             f"FA {r['falsas_alarmas']:>6} | recall {r['recall']:.3f} | FAR {r['far']:.3f} | "
             f"HK {r['hk']:.3f} | valle alertado {r['pct_valle_alertado']:.1f} % | "
             f"anticipación SU [mín, mediana, máx] = [{r['anticipacion_su_min_h']:.0f}, "
             f"{r['anticipacion_su_mediana_h']:.0f}, {r['anticipacion_su_max_h']:.0f}] h")
    prim = tab_su.loc[tab_su["n_desl"] > 0, "primera_hora_high"].dropna()
    if len(prim):
        cuenta = prim.dt.strftime("%d %b %H:%M").value_counts().sort_index()
        _log("Primera hora en High o más de las SU con deslizamiento: "
             + ", ".join(f"{h}: {n}" for h, n in cuenta.items()))
    cens = int(ok.get("censurada_high", pd.Series(dtype=bool)).sum()) if len(ok) else 0
    if cens:
        _log(f"   AVISO: {cens} deslizamientos ya estaban en High al inicio de la "
             "ventana; su anticipación es mayor que la reportada.")
    return niveles, conting


# ============================================================
# MAIN
# ============================================================

def _args(argv: List[str]):
    eventos = list(EVENTOS_VALIDAR)
    it = iter(argv)
    for a in it:
        if a == "eventos":                    # se acepta por compatibilidad
            continue
        elif a == "--eventos":
            eventos = [e.strip() for e in next(it).split(",") if e.strip()]
        else:
            raise SystemExit(f"Argumento desconocido: {a}\n{__doc__}")
    desconocidos = [e for e in eventos if e not in M.EVENTOS]
    if desconocidos:
        raise SystemExit(f"Eventos desconocidos: {desconocidos}. "
                         f"Opciones: {sorted(M.EVENTOS)}")
    return eventos


def main(argv: Optional[List[str]] = None) -> None:
    eventos = _args(sys.argv[1:] if argv is None else argv)
    os.makedirs(M.OUT_DIR, exist_ok=True)
    logging.basicConfig(filename=os.path.join(M.OUT_DIR, "validacion_cap5.log"),
                        level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    motor = Motor()
    if VERIFICAR and eventos:
        verificar_motor(motor, eventos[0])

    tabs_n, tabs_c = [], []
    for tag in eventos:
        n, c = validar_evento(motor, tag)
        tabs_n.append(n)
        tabs_c.append(c)
    if tabs_n:
        pd.concat(tabs_n).to_csv(
            os.path.join(M.OUT_DIR, "validacion_eventos_niveles.csv"), index=False)
        pd.concat(tabs_c).to_csv(
            os.path.join(M.OUT_DIR, "validacion_eventos_contingencia.csv"), index=False)
    _log("Listo.")


if __name__ == "__main__":
    main()
