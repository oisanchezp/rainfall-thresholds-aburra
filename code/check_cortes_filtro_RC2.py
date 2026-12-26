#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_cortes_filtro_RC2.py
==========================
Cifras que se añadieron al artículo en la revisión del preprint egusphere-2026-6736.
Responden a dos comentarios del segundo revisor (RC2); E11, M2, M3 y M4 son los
códigos de esos comentarios:

  E11  ¿Son comparables las escalas de probabilidad de las 100 corridas, como para
       aplicar los cortes medianos al modelo de la corrida representativa?
  M3   ¿Qué descartó cada criterio del filtro de lluvia, con qué lluvia de 2 a 7
       días, y con qué frecuencia el criterio de 30 días deja en Low una lluvia
       de 24 h?

De paso imprime dos tablas cortas para M2 y M4 (cobertura, municipio y años de
los deslizamientos de entrenamiento; conteos de la validación de los dos eventos).

SOLO LEE: el gpkg, las series de lluvia y las salidas de mc_set_c.py y de
plot_thresholds.ipynb. No reentrena los modelos del artículo ni toca sus
salidas. Todo lo que escribe queda en OUT_DIR/check_RC2/ (incluida la copia de
holdout_events.csv que genera mc_common.load_slope_units).

USO (en la carpeta de mc_common.py, con el mismo entorno de las corridas):

    python check_cortes_filtro_RC2.py                 # todo; unos minutos (lee las series)
    python check_cortes_filtro_RC2.py --solo-cortes   # solo E11, sin leer las series
    python check_cortes_filtro_RC2.py --sin-corridas  # no reajusta el GAM de cada corrida

El reajuste de las corridas parte de las muestras guardadas (set_C_mc_muestras.csv.gz),
comprueba que el AUROC de cada una sea el de set_C_mc_metrics.csv y no escribe nada
fuera de check_RC2/.

El resumen que imprime al final queda también en
OUT_DIR/check_RC2/check_cortes_filtro_RC2.txt.

Versión del 25 dic 2026 (b): corrige el conteo de horas del bloque B con pandas 3.
"""
import logging
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import mc_common as mcc
from mc_common import CFG

warnings.filterwarnings("ignore")

TAG = "check_cortes_filtro_RC2"
SOLO_CORTES = "--solo-cortes" in sys.argv[1:]
CON_CORRIDAS = "--sin-corridas" not in sys.argv[1:]

DIR_MC = CFG["OUT_DIR"]                      # aquí están las salidas del artículo
OUT = os.path.join(DIR_MC, "check_RC2")
os.makedirs(OUT, exist_ok=True)
CFG["OUT_DIR"] = OUT                         # nada se escribe fuera de esta carpeta
logging.basicConfig(filename=os.path.join(OUT, TAG + ".log"), level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s")

SET = "set_C"
COL_F = CFG["COL_FECHA"]
U1, U30 = float(CFG["UMBRAL_1D"]), float(CFG["UMBRAL_30D"])
K_LTR = int(CFG["LTR_DAYS"]) + 1             # 31 d: P = R31 - R1
NIVELES = [("P_TPR95", "Medium", 0.95), ("P_TPR85", "High", 0.85), ("P_TPR70", "Very high", 0.70)]
T0 = time.time()

RES = []                                     # líneas del resumen


def r(texto: str = "") -> None:
    """Añade una línea al resumen (y al log)."""
    RES.append(texto)
    logging.info(texto)


def paso(texto: str) -> None:
    print(f"[{time.time() - T0:6.0f} s] {texto}", flush=True)


def correr(nombre: str, fn) -> None:
    """Ejecuta un bloque; si falla, lo anota y sigue con los demás."""
    paso(nombre)
    try:
        fn()
    except Exception as e:                   # un bloque no debe tumbar a los otros
        logging.exception("El bloque '%s' falló.", nombre)
        r(f"[{nombre}] FALLÓ ({type(e).__name__}: {e}). El detalle está en {TAG}.log")


def q(x, p: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else np.nan


def leer_muestras() -> pd.DataFrame:
    ruta = os.path.join(DIR_MC, f"{SET}_mc_muestras.csv.gz")
    if not os.path.isfile(ruta):
        raise FileNotFoundError(f"No encontré {ruta}")
    try:
        d = pd.read_csv(ruta, low_memory=False, float_precision="round_trip")
    except Exception:                        # versiones viejas de pandas
        d = pd.read_csv(ruta, low_memory=False)
    if "parte" not in d.columns:
        raise KeyError("Las muestras guardadas no tienen la columna 'parte' (train/test).")
    return d


# ====================================================================
# A. E11: cortes de probabilidad entre corridas
# ====================================================================
EST = {}                                     # lo que comparten los bloques A1 a A3


def a1_cortes() -> None:
    r_thr = os.path.join(DIR_MC, f"{SET}_mc_thresholds.csv")
    r_met = os.path.join(DIR_MC, f"{SET}_mc_metrics.csv")
    thr = pd.read_csv(r_thr)
    met = pd.read_csv(r_met)
    thr = thr[thr["model"] == "GAM"]
    met = met[met["model"] == "GAM"]
    n_runs = int(met["run_id"].nunique())
    med_auc = float(met["auc"].median())
    rep = int(met.loc[(met["auc"] - med_auc).abs().idxmin(), "run_id"])   # como plot_thresholds

    # el modelo que usan los mapas es el de gam_set_C_star.joblib: manda su corrida
    gam, rep_job = None, None
    r_job = os.path.join(DIR_MC, "gam_set_C_star.joblib")
    if os.path.isfile(r_job):
        try:
            import joblib
            pack = joblib.load(r_job)
            gam, rep_job = pack["gam"], int(pack["run_star"])
        except Exception as e:
            logging.exception("No pude leer %s", r_job)
            r(f"[E11] No pude leer gam_set_C_star.joblib ({type(e).__name__}: {e}); "
              "reajusto la corrida representativa desde las muestras.")
    else:
        r("[E11] No encontré gam_set_C_star.joblib; reajusto la corrida representativa "
          "desde las muestras.")
    if rep_job is not None and rep_job != rep:
        r(f"[E11] OJO: el joblib guarda la corrida {rep_job} y la de AUROC más cercano a la "
          f"mediana es la {rep}. Uso la del joblib, que es la de los mapas.")
        rep = rep_job

    piv = thr.pivot_table(index="run_id", columns="thr_level", values="threshold")
    tpr = thr.pivot_table(index="run_id", columns="thr_level", values="tpr")
    fpr = thr.pivot_table(index="run_id", columns="thr_level", values="fpr")
    EST.update(thr=thr, met=met, rep=rep, gam=gam, piv=piv, n_runs=n_runs,
               med={k: float(piv[k].median()) for k, _, _ in NIVELES})

    fila_rep = met[met["run_id"] == rep].iloc[0]
    r("=" * 78)
    r("E11. CORTES DE PROBABILIDAD ENTRE CORRIDAS (set C, GAM)")
    r("=" * 78)
    r(f"[E11-0] corridas = {n_runs} | corrida representativa = {rep} | AUROC de esa corrida = "
      f"{fila_rep['auc']:.4f} | mediana de las corridas = {med_auc:.4f}")
    for m in ("ap", "brier"):
        if m in met.columns:
            r(f"[E11-0] {m}: representativa = {fila_rep[m]:.4f} | corridas: mediana "
              f"{met[m].median():.4f}, P25-P75 {met[m].quantile(.25):.4f}-{met[m].quantile(.75):.4f}")
    r("[E11-1] Corte de cada corrida (su propio corte), por nivel:")
    r("        nivel       mediana   P25     P75     P5      P95     mín     máx   | representativa "
      "(percentil entre las corridas)")
    for key, nom, _ in NIVELES:
        x = piv[key].dropna().to_numpy()
        prop = float(piv.loc[rep, key])
        r(f"        {nom:<10} {np.median(x):7.3f} {q(x, 25):7.3f} {q(x, 75):7.3f} {q(x, 5):7.3f} "
          f"{q(x, 95):7.3f} {x.min():7.3f} {x.max():7.3f}   | {prop:7.3f} "
          f"(P{100 * (x <= prop).mean():.0f})")
    r("[E11-2] TPR alcanzado y FPR con el corte propio de cada corrida (parte de prueba):")
    for key, nom, obj in NIVELES:
        r(f"        {nom:<10} objetivo {100 * obj:.0f} % | TPR: mediana {100 * tpr[key].median():5.1f} %, "
          f"P5-P95 {100 * q(tpr[key], 5):5.1f}-{100 * q(tpr[key], 95):5.1f} | FPR: mediana "
          f"{100 * fpr[key].median():4.1f} %, P5-P95 {100 * q(fpr[key], 5):4.1f}-{100 * q(fpr[key], 95):4.1f} "
          f"| representativa: TPR {100 * tpr.loc[rep, key]:5.1f} %, FPR {100 * fpr.loc[rep, key]:4.1f} %")


def _datos_corrida(smp: pd.DataFrame, run: int, num, cat):
    d = smp[smp["run_id"] == run].reset_index(drop=True)
    X = d[list(num) + list(cat)].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    y = d["si_no"].astype(int).to_numpy()
    te = (d["parte"].astype(str) == "test").to_numpy()
    return d, X, y, te


def _tasas(y, p, corte: float):
    si, no = y == 1, y == 0
    tp, fp = int((p[si] >= corte).sum()), int((p[no] >= corte).sum())
    return tp, int(si.sum()), fp, int(no.sum())


def _str_necesaria(gam, feat, base: dict, ltr: float, corte: float, malla: np.ndarray) -> float:
    g = pd.DataFrame({"T": malla, "P": float(ltr)})
    for k, v in base.items():
        g[k] = v
    pr = mcc._proba1(gam, g[feat])
    idx = np.where(pr >= corte)[0]
    return float(malla[idx[0]]) if len(idx) else np.nan


def a2_representativa() -> None:
    if "rep" not in EST:
        raise RuntimeError("falta el bloque A1")
    rep, piv, med = EST["rep"], EST["piv"], EST["med"]
    smp = leer_muestras()
    EST["smp"] = smp
    gam = EST["gam"]
    num = ["T", "P", "slope_mean", "curva_mean"] if gam is None else list(gam.num_cols)
    cat = ["cobertura", "suelos", "ENSO"] if gam is None else list(gam.cat_cols)
    feat = num + cat
    d, X, y, te = _datos_corrida(smp, rep, num, cat)
    if gam is None:                           # misma receta de run_montecarlo
        seed = int(CFG["BASE_SEED"]) + rep
        gam = mcc.make_models(num, cat, seed)["GAM"]
        mcc.fit_model(gam, X[~te], y[~te], seed)
    EST.update(gam=gam, num=num, cat=cat, feat=feat, d_rep=d, X_rep=X, y_rep=y, te_rep=te)
    p = mcc._proba1(gam, X[te])
    auc = float(roc_auc_score(y[te], p))
    auc_csv = float(EST["met"].loc[EST["met"]["run_id"] == rep, "auc"].iloc[0])
    ok = "COINCIDE" if abs(auc - auc_csv) < 1e-6 else f"NO COINCIDE (diferencia {auc - auc_csv:+.5f})"
    r(f"[E11-3] Modelo de la corrida representativa sobre su parte de prueba: "
      f"{int((y[te] == 1).sum())} deslizamientos y {int((y[te] == 0).sum())} ausencias | AUROC "
      f"{auc:.4f} frente a {auc_csv:.4f} en set_C_mc_metrics.csv -> {ok}")
    propios = mcc.thresholds_at_tpr(y[te], p)
    r("[E11-3] Lo que capturan los cortes MEDIANOS en la corrida representativa (lo que usan los "
      "mapas), frente a los cortes propios de esa corrida:")
    for key, nom, obj in NIVELES:
        tp, n_si, fp, n_no = _tasas(y[te], p, med[key])
        tp2, _, fp2, _ = _tasas(y[te], p, float(piv.loc[rep, key]))
        r(f"        {nom:<10} corte mediano {med[key]:.3f}: TPR {100 * tp / n_si:5.1f} % ({tp} de {n_si}), "
          f"FPR {100 * fp / n_no:4.1f} % ({fp} de {n_no}) | corte propio {piv.loc[rep, key]:.3f}: "
          f"TPR {100 * tp2 / n_si:5.1f} % ({tp2}), FPR {100 * fp2 / n_no:4.1f} % ({fp2})")
        if abs(propios[key]["threshold"] - float(piv.loc[rep, key])) > 1e-6:
            r(f"        OJO {nom}: el corte recalculado ({propios[key]['threshold']:.4f}) no es el "
              f"del CSV ({piv.loc[rep, key]:.4f})")

    # por qué el TPR alcanzado supera el objetivo: roc_curve() solo devuelve las esquinas
    f0, t0, th0 = roc_curve(y[te], p, drop_intermediate=False)
    txt = []
    for key, nom, obj in NIVELES:
        i = int(np.where(t0 >= obj)[0][0])
        txt.append(f"{nom}: primer corte exacto {th0[i]:.3f} (TPR {100 * t0[i]:.1f} %, FPR "
                   f"{100 * f0[i]:.1f} %) frente a {propios[key]['threshold']:.3f} (TPR "
                   f"{100 * propios[key]['tpr']:.1f} %, FPR {100 * propios[key]['fpr']:.1f} %)")
    r("[E11-4] Corrida representativa, primer corte que alcanza el objetivo con todos los puntos "
      "de la curva ROC frente al que da roc_curve() por defecto (solo las esquinas): "
      + " | ".join(txt))

    # lo mismo en milímetros, en las cuatro condiciones de la figura de umbrales
    if not {"T", "P", "slope_mean", "curva_mean", "cobertura", "suelos", "ENSO"} <= set(feat):
        r("[E11-5] Sin traducción a milímetros: el modelo no tiene las columnas esperadas.")
        return
    cob = d["cobertura"].astype(str)

    def clase(patron: str):
        m = cob.str.contains(patron, case=False, na=False)
        return cob[m].iloc[0] if m.any() else None

    urb, bos = clase("urbano continuo|Continuous urban"), clase("Bosque|Forest")
    suelo = d["suelos"].astype(str).mode().iloc[0]
    curva = float(d["curva_mean"].median())
    ltr = {"P25": q(d["P"], 25), "P50": q(d["P"], 50), "P75": q(d["P"], 75)}
    malla = np.arange(0.0, 250.0 + 1e-9, 0.1)
    EST.update(ref=dict(urb=urb, bos=bos, suelo=suelo, curva=curva, ltr=ltr, malla=malla))
    r(f"[E11-5] Lluvia de 24 h (mm) necesaria para cada nivel con el modelo representativo. "
      f"Condiciones de la figura de umbrales: pendiente 32 grados, curvatura {curva:.5f} (mediana), "
      f"suelo '{suelo}', LTR = {ltr['P50']:.0f} mm (mediana; P25 = {ltr['P25']:.0f}, P75 = {ltr['P75']:.0f}).")
    r("        Para cada nivel: con el corte MEDIANO | con el corte PROPIO de la corrida "
      "representativa | con el P5 y el P95 de los cortes de las corridas")
    for cb, nom_cb in ((urb, "urbano continuo"), (bos, "bosque")):
        if cb is None:
            continue
        for fase in ("El Niño", "La Niña", "Neutro"):
            base = {"slope_mean": 32.0, "curva_mean": curva, "cobertura": cb, "suelos": suelo,
                    "ENSO": fase}
            trozos = []
            for key, nom, _ in NIVELES:
                x = piv[key].dropna().to_numpy()
                v = [_str_necesaria(gam, feat, base, ltr["P50"], c, malla)
                     for c in (med[key], float(piv.loc[rep, key]), q(x, 5), q(x, 95))]
                trozos.append(f"{nom} {v[0]:.1f} | {v[1]:.1f} | {v[2]:.1f} a {v[3]:.1f}")
            r(f"        {nom_cb:<16} {fase:<8}: " + " ;  ".join(trozos))
    ruta_mm = os.path.join(DIR_MC, f"{SET}_thresholds_mm.csv")
    if os.path.isfile(ruta_mm):
        mm = pd.read_csv(ruta_mm)
        if "LTR" in mm.columns:
            mm = mm[mm["LTR"].astype(str).str.contains("P50")]
        r("        set_C_thresholds_mm.csv (lo que dibuja la figura; debe coincidir con la columna "
          "del corte mediano salvo por el paso de la malla):")
        for _, f in mm.iterrows():
            r("        " + " | ".join(f"{c}: {f[c]}" for c in mm.columns if c != "slope"))


def a3_corridas() -> None:
    """Reajusta el GAM de cada corrida desde las muestras guardadas (se salta con --sin-corridas)."""
    for k in ("smp", "gam", "ref"):
        if k not in EST:
            raise RuntimeError("faltan los bloques A1 y A2")
    smp, met, piv, med, rep = EST["smp"], EST["met"], EST["piv"], EST["med"], EST["rep"]
    num, cat, feat, ref = EST["num"], EST["cat"], EST["feat"], EST["ref"]
    p_rep = mcc._proba1(EST["gam"], EST["X_rep"][EST["te_rep"]])
    filas = []
    runs = sorted(int(x) for x in smp["run_id"].unique())
    for n, run in enumerate(runs):
        d, X, y, te = _datos_corrida(smp, run, num, cat)
        seed = int(CFG["BASE_SEED"]) + run
        gam = mcc.make_models(num, cat, seed)["GAM"]
        mcc.fit_model(gam, X[~te], y[~te], seed)
        p = mcc._proba1(gam, X[te])
        fila = {"run_id": run, "auc": float(roc_auc_score(y[te], p)),
                "auc_csv": float(met.loc[met["run_id"] == run, "auc"].iloc[0])}
        for key, nom, _ in NIVELES:
            tp, n_si, fp, n_no = _tasas(y[te], p, med[key])
            fila[f"tpr_{key}"], fila[f"fpr_{key}"] = tp / n_si, fp / n_no
        # el mismo conjunto para todas: la parte de prueba de la corrida representativa
        pc = mcc._proba1(gam, EST["X_rep"][EST["te_rep"]])
        fila["rho"] = float(pd.Series(pc).corr(pd.Series(p_rep), method="spearman"))
        fila["dif_abs"] = float(np.mean(np.abs(pc - p_rep)))
        for key, nom, _ in NIVELES:
            fila[f"coincide_{key}"] = float(np.mean((pc >= med[key]) == (p_rep >= med[key])))
        for cb, nom_cb in ((ref["urb"], "urb"), (ref["bos"], "bos")):
            if cb is None:
                continue
            base = {"slope_mean": 32.0, "curva_mean": ref["curva"], "cobertura": cb,
                    "suelos": ref["suelo"], "ENSO": "El Niño"}
            for key, nom, _ in NIVELES:
                fila[f"mm_prop_{nom_cb}_{key}"] = _str_necesaria(
                    gam, feat, base, ref["ltr"]["P50"], float(piv.loc[run, key]), ref["malla"])
                fila[f"mm_med_{nom_cb}_{key}"] = _str_necesaria(
                    gam, feat, base, ref["ltr"]["P50"], med[key], ref["malla"])
        filas.append(fila)
        if (n + 1) % 10 == 0:
            paso(f"   corridas reajustadas: {n + 1} de {len(runs)}")
    T = pd.DataFrame(filas)
    T.to_csv(os.path.join(OUT, "check_corridas.csv"), index=False)
    dif = (T["auc"] - T["auc_csv"]).abs()
    r(f"[E11-6] GAM reajustado en {len(T)} corridas desde las muestras guardadas. AUROC igual al "
      f"de set_C_mc_metrics.csv (tolerancia 1e-6) en {int((dif < 1e-6).sum())}; diferencia máxima "
      f"{dif.max():.6f}")
    r("[E11-6] Cortes MEDIANOS aplicados al modelo de cada corrida, sobre su parte de prueba:")
    for key, nom, obj in NIVELES:
        r(f"        {nom:<10} TPR: mediana {100 * T[f'tpr_{key}'].median():5.1f} %, P5-P95 "
          f"{100 * q(T[f'tpr_{key}'], 5):5.1f}-{100 * q(T[f'tpr_{key}'], 95):5.1f} | FPR: mediana "
          f"{100 * T[f'fpr_{key}'].median():4.1f} %, P5-P95 {100 * q(T[f'fpr_{key}'], 5):4.1f}-"
          f"{100 * q(T[f'fpr_{key}'], 95):4.1f}")
    r(f"[E11-7] Los modelos de las corridas sobre las mismas observaciones (parte de prueba de la "
      f"representativa): correlación de Spearman con el modelo representativo, mediana "
      f"{T['rho'].median():.3f} (mínimo {T['rho'].min():.3f}) | diferencia media absoluta de "
      f"probabilidad, mediana {T['dif_abs'].median():.3f} (P95 {q(T['dif_abs'], 95):.3f}) | "
      "observaciones con el mismo lado del corte mediano que el modelo representativo: "
      + ", ".join(f"{nom} {100 * T[f'coincide_{key}'].median():.1f} %" for key, nom, _ in NIVELES))
    r("[E11-8] Lluvia de 24 h (mm) para cada nivel, El Niño, LTR mediana: mediana y P5-P95 entre "
      "corridas de [modelo de la corrida + su corte propio] y de [modelo de la corrida + corte mediano]")
    for nom_cb, etiqueta in (("urb", "urbano continuo"), ("bos", "bosque")):
        if f"mm_prop_{nom_cb}_P_TPR95" not in T.columns:
            continue
        trozos = []
        for key, nom, _ in NIVELES:
            a, b = T[f"mm_prop_{nom_cb}_{key}"], T[f"mm_med_{nom_cb}_{key}"]
            trozos.append(f"{nom}: propio {a.median():.1f} ({q(a, 5):.1f}-{q(a, 95):.1f}), "
                          f"mediano {b.median():.1f} ({q(b, 5):.1f}-{q(b, 95):.1f})")
        r(f"        {etiqueta:<16}: " + " ; ".join(trozos))


# ====================================================================
# B. M3: qué descarta el filtro de lluvia
# ====================================================================
def b_filtro() -> None:
    su = mcc.load_slope_units()
    gpl = mcc.read_pluvios_gdf(su.crs)
    paso("   leyendo las series de los pluviómetros")
    cache = mcc.build_gauge_cache(gpl["Codigo"].tolist())
    corte = pd.Timestamp(CFG["HOLDOUT_START"])

    ev = mcc.nearest_gauge(mcc.all_events().copy(), gpl, set(cache.keys()))
    ev = pd.DataFrame(ev.drop(columns="geometry")).reset_index(drop=True)
    ev[COL_F] = pd.to_datetime(ev[COL_F])
    pre = ev[ev[COL_F] < corte].copy().reset_index(drop=True)
    ks = sorted({1, 2, 3, 5, 7, 30, K_LTR})
    pre = mcc.add_rain(pre, cache, k_list=ks)          # la misma función del pipeline
    pre = mcc.merge_oni(pre)
    R = {k: pre[f"{k}d"].astype(float) for k in ks}

    est = [c for c in list(CFG["STATIC_NUM"]) + list(CFG["STATIC_CAT"]) if c in pre.columns]
    c1 = R[1].notna() & (R[1] <= U1)
    c30 = R[1].notna() & (R[1] > U1) & R[30].notna() & (R[30] <= U30)
    sin_dato = R[1].isna() | ((R[1] > U1) & R[30].isna())
    pasa = R[1].notna() & R[30].notna() & (R[1] > U1) & (R[30] > U30)
    falta = pasa & (R[K_LTR].isna() | pre["ENSO"].isna() | pre[est].isna().any(axis=1))
    entra = pasa & ~falta
    pre["grupo"] = np.select([c1, c30, sin_dato, falta, entra],
                             ["24h_bajo", "30d_bajo", "sin_dato", "pasa_sin_predictor", "entra"],
                             default="?")

    # mayor lluvia de 24 h entre las ventanas que terminan en las 48 h previas al registro
    pico = np.full(len(pre), np.nan)
    for i, (cod, t) in enumerate(zip(pre["Codigo_pluvio"], pre[COL_F])):
        if pd.isna(cod) or int(cod) not in cache:
            continue
        cs, cv = cache[int(cod)]
        v = [mcc.rain_at(cs, cv, t - pd.Timedelta(hours=h), 1) for h in range(0, 49)]
        v = [x for x in v if np.isfinite(x)]
        pico[i] = max(v) if v else np.nan
    pre["pico24_48h"] = pico
    cols = [c for c in ["su_uid", COL_F, "municipio", "cobertura", "tipo_movimiento",
                        "Codigo_pluvio", "dist_pluv_m", *[f"{k}d" for k in ks], "pico24_48h",
                        "ENSO", "grupo"] if c in pre.columns]
    pre[cols].round(2).to_csv(os.path.join(OUT, "check_filtro_registros.csv"), index=False)

    n_si = None
    if "met" in EST and "n_si" in EST["met"].columns:
        n_si = int(EST["met"]["n_si"].median())
    r("=" * 78)
    r("M3. QUÉ DESCARTA EL FILTRO DE LLUVIA")
    r("=" * 78)
    r(f"[M3-0] Filtro: 24 h > {U1:g} mm y 30 d > {U30:g} mm (el acumulado de 30 d incluye las "
      f"últimas 24 h) | cobertura mínima de datos {100 * CFG['MIN_COV']:.0f} % | corte "
      f"{corte.date()} | pluviómetros con serie: {len(cache)}")
    cuenta = pre["grupo"].value_counts()
    r(f"[M3-1] Registros antes del corte: {len(pre)} | entran al entrenamiento: {int(entra.sum())}"
      + (f" (las corridas guardadas tienen {n_si}: "
         f"{'COINCIDE' if n_si == int(entra.sum()) else 'NO COINCIDE'})" if n_si is not None else "")
      + f" | 24 h <= {U1:g} mm: {int(c1.sum())} | 24 h > {U1:g} y 30 d <= {U30:g} mm: "
        f"{int(c30.sum())} | sin dato suficiente de lluvia: {int(sin_dato.sum())} | pasan el filtro "
        f"pero les falta la lluvia de {K_LTR} d, la fase ENSO o un predictor: {int(falta.sum())}"
      + (f" | sin clasificar: {int(cuenta.get('?', 0))}" if cuenta.get("?", 0) else ""))
    fin = pre["Codigo_pluvio"].map(lambda c: cache[int(c)][0].index[-1]
                                   if pd.notna(c) and int(c) in cache else pd.NaT)
    n_tarde = int((pre[COL_F].dt.floor("h") > pd.to_datetime(fin)).sum())
    if n_tarde:
        r(f"[M3-1] OJO: {n_tarde} registros tienen fecha posterior al final de la serie de su "
          "pluviómetro (rain_at les da la última ventana de la serie).")

    g1 = pre[c1]
    if len(g1):
        a = {k: g1[f"{k}d"].astype(float) for k in ks}
        r(f"[M3-2] Los {len(g1)} registros con 24 h <= {U1:g} mm. Mediana (mm): 24 h "
          f"{a[1].median():.1f} | 48 h {a[2].median():.1f} | 72 h {a[3].median():.1f} | 5 d "
          f"{a[5].median():.1f} | 7 d {a[7].median():.1f} | 30 d {a[30].median():.1f}")
        r(f"        con 48 h > {U1:g}: {int((a[2] > U1).sum())} | 72 h > {U1:g}: {int((a[3] > U1).sum())} "
          f"| 72 h > 30: {int((a[3] > 30).sum())} | 5 d > 30: {int((a[5] > 30).sum())} | 7 d > 30: "
          f"{int((a[7] > 30).sum())} | 7 d > 50: {int((a[7] > 50).sum())} | 7 d <= {U1:g} (casi sin "
          f"lluvia en la semana): {int((a[7] <= U1).sum())} | 30 d <= {U30:g}: "
          f"{int((a[30] <= U30).sum())} | sin dato de 30 d: {int(a[30].isna().sum())}")
        r(f"        con alguna ventana de 24 h > {U1:g} mm que termina en las 48 h previas: "
          f"{int((g1['pico24_48h'] > U1).sum())} | > 30 mm: {int((g1['pico24_48h'] > 30).sum())}")
    g30 = pre[c30]
    if len(g30):
        r(f"[M3-3] Los {len(g30)} registros con 24 h > {U1:g} y 30 d <= {U30:g} mm: lluvia de 24 h, "
          f"mediana {g30['1d'].median():.1f} mm, máximo {g30['1d'].max():.1f} mm | con 24 h > 30 mm: "
          f"{int((g30['1d'] > 30).sum())} | lluvia de 30 d, mediana {g30['30d'].median():.1f} mm")
    else:
        r(f"[M3-3] Ningún registro tiene 24 h > {U1:g} mm y 30 d <= {U30:g} mm.")
    ge = pre[entra]
    r(f"[M3-4] Los {len(ge)} que entran: lluvia de 24 h, mediana {ge['1d'].median():.1f} mm | de 30 d, "
      f"mediana {ge['30d'].median():.1f} mm, mínimo {ge['30d'].min():.1f} mm | con 30 d < 100 mm: "
      f"{int((ge['30d'] < 100).sum())}")

    # --- frecuencia en el registro de los pluviómetros
    paso("   contando horas de los pluviómetros")
    bordes = [U1, 20, 30, 40, 50, np.inf]
    etiq = [f"{U1:g}-20", "20-30", "30-40", "40-50", ">50"]
    tot = pd.Series(0.0, index=etiq)
    bajo = pd.Series(0.0, index=etiq)
    h_val = 0
    H1 = int(CFG["H1"])
    for cod, (cs, cv) in cache.items():
        r24 = (cs - cs.shift(H1)).to_numpy(dtype=float)
        r30 = (cs - cs.shift(30 * H1)).to_numpy(dtype=float)
        # np.array(...) hace una copia: con pandas 3, to_numpy() devuelve un arreglo de
        # solo lectura y las operaciones en el sitio (&=) fallan.
        ok = np.array(((cv - cv.shift(H1)) >= CFG["MIN_COV"] * H1)
                      & ((cv - cv.shift(30 * H1)) >= CFG["MIN_COV"] * 30 * H1), dtype=bool)
        ok = ok & np.asarray(cs.index < corte)
        h_val += int(ok.sum())
        ok = ok & (r24 > U1)
        clase = pd.Series(pd.cut(r24[ok], bordes, labels=etiq, right=True))
        tot += clase.value_counts().reindex(etiq).fillna(0).to_numpy()
        bajo += clase[r30[ok] <= U30].value_counts().reindex(etiq).fillna(0).to_numpy()
    T5 = pd.DataFrame({"horas": tot.astype(int), "con_30d_bajo": bajo.astype(int)})
    T5["pct_en_Low"] = (100 * bajo / tot.replace(0, np.nan)).round(2)
    T5.to_csv(os.path.join(OUT, "check_filtro_horas.csv"))
    r(f"[M3-5] Horas-pluviómetro antes del corte con datos suficientes: {h_val} | con 24 h > "
      f"{U1:g} mm: {int(tot.sum())} ({100 * tot.sum() / max(h_val, 1):.1f} %) | de esas, con 30 d <= "
      f"{U30:g} mm (quedan en Low por el criterio de 30 d): {int(bajo.sum())} "
      f"({100 * bajo.sum() / max(tot.sum(), 1):.2f} %)")
    r("        por lluvia de 24 h (mm): " + " | ".join(
        f"{e}: {int(bajo[e])} de {int(tot[e])} ({T5.loc[e, 'pct_en_Low']:.2f} %)" for e in etiq))

    # --- M2: dónde y cuándo están los deslizamientos de entrenamiento
    r("=" * 78)
    r("M2 y M4. TABLAS CORTAS")
    r("=" * 78)
    # todas las unidades: load_slope_units() quita las filas de los eventos del hold-out
    su_u = pd.concat([pd.DataFrame(su.drop(columns="geometry")),
                      pd.DataFrame(mcc.all_events().drop(columns="geometry"))],
                     ignore_index=True).drop_duplicates("su_uid")
    if "cobertura" in ge.columns:
        cob_e = ge["cobertura"].value_counts()
        cob_u = su_u["cobertura"].value_counts()
        r(f"[M2-1] Cobertura de los {len(ge)} deslizamientos de entrenamiento frente a la de las "
          f"{len(su_u)} slope units: " + " | ".join(
              f"{c}: {int(n)} ({100 * n / len(ge):.1f} %) frente a {100 * cob_u.get(c, 0) / len(su_u):.1f} %"
              for c, n in cob_e.items()))
    if "municipio" in ge.columns:
        mun = ge["municipio"].fillna("sin dato").value_counts()
        r(f"[M2-2] Municipio de los {len(ge)} deslizamientos de entrenamiento: "
          + ", ".join(f"{m} {int(n)}" for m, n in mun.items()))
    an = ge[COL_F].dt.year
    r(f"[M2-3] Años de los {len(ge)} deslizamientos de entrenamiento: entre 2020 y 2024, "
      f"{int(((an >= 2020) & (an <= 2024)).sum())} | por año: "
      + ", ".join(f"{int(a)}: {int(n)}" for a, n in an.value_counts().sort_index().items()))


def c_validacion() -> None:
    """M4: conteos de la validación de los dos eventos, si el archivo existe."""
    base = os.path.dirname(os.path.normpath(DIR_MC))
    ruta = os.path.join(base, "Mapas", "validacion_eventos_contingencia.csv")
    if not os.path.isfile(ruta):
        r(f"[M4-1] No encontré {ruta}; no hace falta (las cifras salen de la Tabla 5).")
        return
    v = pd.read_csv(ruta)
    r("[M4-1] validacion_eventos_contingencia.csv (slope units alertadas con y sin deslizamientos):")
    cols = [c for c in ["evento", "tag", "alertada", "aciertos", "omisiones", "falsas_alarmas",
                        "pct_valle_alertado"] if c in v.columns]
    for _, f in v[cols].iterrows():
        extra = ""
        if {"aciertos", "falsas_alarmas"} <= set(cols) and (f["aciertos"] + f["falsas_alarmas"]) > 0:
            extra = (f" | de las alertadas, con deslizamiento: "
                     f"{100 * f['aciertos'] / (f['aciertos'] + f['falsas_alarmas']):.2f} %")
        r("        " + " | ".join(f"{c} = {f[c]}" for c in cols) + extra)


# ====================================================================
# Ejecución
# ====================================================================
r("RESUMEN (check_cortes_filtro_RC2.py, versión del 25 dic 2026 b)")
correr("A1. Cortes de las corridas", a1_cortes)
correr("A2. Corrida representativa con los cortes medianos", a2_representativa)
if CON_CORRIDAS:
    correr("A3. GAM de cada corrida desde las muestras guardadas", a3_corridas)
if not SOLO_CORTES:
    correr("B. Filtro de lluvia: registros descartados y horas de los pluviómetros", b_filtro)
    correr("C. Validación de los eventos", c_validacion)
r(f"(tiempo total: {time.time() - T0:.0f} s)")

texto = "\n".join(RES)
ruta_txt = os.path.join(OUT, TAG + ".txt")
with open(ruta_txt, "w", encoding="utf-8") as fh:
    fh.write(texto + "\n")
print("\n" + "#" * 78)
print(texto)
print("#" * 78)
print(f"\nCopia en {ruta_txt}")
