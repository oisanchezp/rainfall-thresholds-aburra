"""
check_muestras_RC2.py: cifras descriptivas de las muestras guardadas
====================================================================
Cifras de las observaciones de las corridas Monte Carlo que se añadieron al
artículo en la revisión del preprint egusphere-2026-6736. Los códigos entre
paréntesis son los de los comentarios del segundo revisor (RC2): E15
(escalón de 30 mm), E6 (fecha del mapa de coberturas), E7 (distancia al
pluviómetro), E3 (tamaño de las slope units) y los mayores 1 y 2 (lluvia y
periodo de las ausencias). Al final imprime un resumen con una columna por
set.

Solo LEE los archivos set_A/B/C_mc_muestras.csv.gz que dejaron
mc_set_a.py, mc_set_b.py y mc_set_c.py, y el gpkg de slope units. No
entrena nada, no escribe en las salidas del artículo y tarda menos de un
minuto.

USO (en la carpeta de mc_common.py, con el mismo entorno):
    python check_muestras_RC2.py
    python check_muestras_RC2.py /ruta/de/las/salidas              # muestras en otra carpeta
    python check_muestras_RC2.py /ruta/de/las/salidas /ruta/su.gpkg  # y el gpkg en otra ruta

Para cada set imprime:
    - corridas, deslizamientos y ausencias;
    - la lluvia de 24 h por clases, en cada clase            (E15, mayor 1);
    - % de deslizamientos con 30 mm o más y % de ausencias
      con menos de 30 mm                                      (E15, mayor 1);
    - la lluvia de los 30 días previos a esas 24 h en cada
      clase, y el AUROC de cada lluvia usada sola             (mayor 1);
    - cuántas observaciones de cada clase quedan en la parte
      de prueba de cada corrida                               (mayor 1);
    - % de cada clase entre 2020 y 2024 y antes de 2020       (E6, mayor 2);
    - la cobertura de cada clase, en los sets B y C           (E6, mayor 2);
    - la distancia al pluviómetro de cada clase               (E7);
    - el área de la slope unit de cada clase y el AUROC del
      área sola                                               (E3).
Y para las slope units del gpkg (E3): el área (mediana y percentiles), el
área total y qué parte del valle cubre, el área de las unidades con y sin
registros del inventario, el AUROC del área sola, el % de unidades con
registros por cuartil de área, y cómo cambia el área con la pendiente y
con la cobertura.

Lo mismo queda en check_muestras_RC2.txt, junto a las muestras.

Versión del 25 dic 2026.
"""

import os
import sys

import numpy as np
import pandas as pd

CLASES_MM = [10, 20, 30, 40, 50, 100, np.inf]          # lluvia de 24 h (mm)
ETIQUETAS = ["10-20", "20-30", "30-40", "40-50", "50-100", ">100"]
CORTE_MM = 30.0                                         # el escalón del random forest
SETS = ("set_A", "set_B", "set_C")
AREA_VALLE_KM2 = 1152.0                                 # área metropolitana, la cifra de la Sección 2.1
# Mismos candidatos y mismo orden que mc_common.asignar_su_uid
SU_ID_CANDIDATOS = ("su_uid", "su_id", "SU_ID", "Id", "id", "cat", "DN", "fid")


# ------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------

def cfg_de_mc_common() -> dict:
    """CFG de mc_common si se puede importar; si no, un diccionario vacío."""
    try:
        from mc_common import CFG
        return CFG
    except Exception:                                   # sin mc_common se sigue con lo que haya
        return {}


def carpeta_de_muestras(cfg: dict) -> str:
    """Carpeta de las muestras: el primer argumento, o CFG['OUT_DIR']."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    if "OUT_DIR" not in cfg:
        raise SystemExit("No pude importar mc_common. Pasa la carpeta de las muestras como argumento.")
    return cfg["OUT_DIR"]


def columna_fecha(d: pd.DataFrame, cfg: dict) -> str:
    """Columna de fecha: la de CFG si existe; si no, la primera que parezca fecha."""
    if cfg.get("COL_FECHA") in d.columns:
        return cfg["COL_FECHA"]
    for c in d.columns:
        if "fecha" in c.lower() or "date" in c.lower():
            return c
    raise KeyError("No encuentro la columna de fecha en las muestras.")


def pct(mascara: pd.Series) -> float:
    """Porcentaje de verdaderos, con un decimal."""
    return round(100.0 * float(mascara.mean()), 1) if len(mascara) else float("nan")


def clave_su(serie: pd.Series) -> pd.Series:
    """Clave de texto del identificador de slope unit, igual para 12, 12.0 y '12'."""
    num = pd.to_numeric(serie, errors="coerce")
    if num.notna().all() and (num == num.round()).all():
        return num.astype("int64").astype(str)
    return serie.astype(str)


def auroc(valores_si, valores_no) -> float:
    """Probabilidad de que un valor de la primera clase supere a uno de la segunda.

    Es el AUROC de usar la variable sola como puntaje (empates = 0.5).
    0.5 significa que la variable no separa las clases.
    """
    a = np.asarray(valores_si, dtype=float)
    b = np.asarray(valores_no, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    rangos = pd.Series(np.concatenate([a, b])).rank(method="average").to_numpy()
    return float((rangos[:len(a)].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def cuantiles(x: pd.Series, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> list:
    return [float(v) for v in x.quantile(list(qs)).to_numpy()]


def columna_ltr(d: pd.DataFrame, cfg: dict):
    """Columna con la lluvia de LTR_DAYS + 1 días (por defecto, 31d).

    La lluvia de largo plazo del artículo es esa lluvia menos la de 24 h:
    los 30 días que preceden a las últimas 24 h. Devuelve None si no está.
    """
    k = int(cfg.get("LTR_DAYS", 30)) + 1
    for c in (f"{k}d", "31d"):
        if c in d.columns:
            return c
    return None


PRUEBA = {"test", "prueba", "te", "val"}
ENTRENAMIENTO = {"train", "entrenamiento", "tr"}


NOMBRES_PRUEBA = {"test", "is_test", "es_test", "es_prueba", "en_prueba"}


def mascara_prueba(d: pd.DataFrame):
    """Serie booleana: True si la observación quedó en la parte de prueba.

    No se conoce el nombre de la columna. Se busca una de texto cuyos valores
    sean solo train/test (o entrenamiento/prueba) y, si no hay, una de ceros
    y unos llamada test, is_test, es_test o parecido. Devuelve (None, None)
    si no encuentra ninguna.
    """
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_datetime64_any_dtype(d[c]):
            continue
        vals = {str(v).strip().lower() for v in d[c].dropna().unique()[:20]}
        if vals and vals <= (PRUEBA | ENTRENAMIENTO) and vals & PRUEBA:
            return c, d[c].astype(str).str.strip().str.lower().isin(PRUEBA)
    for c in d.columns:
        if str(c).strip().lower() in NOMBRES_PRUEBA:
            num = pd.to_numeric(d[c], errors="coerce")
            if num.notna().all() and set(num.unique()) <= {0, 1}:
                return c, num.astype(int) == 1
    return None, None


def auroc_por_corrida(d: pd.DataFrame, valores: pd.Series) -> float:
    """Mediana, entre corridas, del AUROC de una variable usada sola."""
    aucs = []
    for _, idx in d.groupby("run_id").indices.items():
        sub = d.iloc[idx]
        v = valores.iloc[idx]
        a = auroc(v[(sub["si_no"] == 1).to_numpy()], v[(sub["si_no"] == 0).to_numpy()])
        if not np.isnan(a):
            aucs.append(a)
    return float(np.median(aucs)) if aucs else float("nan")


# ------------------------------------------------------------
# Slope units (E3)
# ------------------------------------------------------------

def leer_slope_units(cfg: dict):
    """Una fila por slope unit: área (ha), registros del inventario, pendiente y cobertura.

    Lee el gpkg directamente (no llama a load_slope_units, que reescribe
    holdout_events.csv). Devuelve (tabla, mensaje); la tabla es None si no
    se pudo leer.
    """
    try:
        import geopandas as gpd
    except ImportError:
        return None, "Sin geopandas: no se calculó el tamaño de las slope units."
    ruta = sys.argv[2] if len(sys.argv) > 2 else cfg.get("PATH_SU_GPKG")
    if not ruta or not os.path.isfile(ruta):
        return None, f"No encuentro el gpkg de slope units ({ruta}): no se calculó su tamaño."
    capa = cfg.get("LAYER", "slope_units_cap5")         # la capa del artículo si no hay CFG
    try:
        su = gpd.read_file(ruta, layer=capa) if capa else gpd.read_file(ruta)
    except Exception:                                   # el gpkg no tiene esa capa: se lee la primera
        su = gpd.read_file(ruta)
    if su.crs is None:
        return None, "El gpkg no tiene CRS: no se calculó el tamaño de las slope units."
    if su.crs.is_geographic:
        su = su.to_crs("EPSG:3116")                     # metros, como en mc_common

    col_id = next((c for c in SU_ID_CANDIDATOS if c in su.columns), None)
    if col_id is not None:
        uid = clave_su(su[col_id])
    else:                                               # igual que mc_common: huella de la geometría
        uid = pd.Series(pd.factorize(su.geometry.apply(lambda g: g.wkb))[0], index=su.index).astype(str)
    col_y = cfg.get("COL_TARGET", "mm_si")
    es_registro = (su[col_y] == 1) if col_y in su.columns else pd.Series(False, index=su.index)

    tabla = pd.DataFrame({"uid": uid.to_numpy(),
                          "area_ha": su.geometry.area.to_numpy() / 1e4,
                          "registro": es_registro.to_numpy()})
    for c in ("slope_mean", "cobertura"):
        if c in su.columns:
            tabla[c] = su[c].to_numpy()
    agg = {"area_ha": ("area_ha", "first"), "n_registros": ("registro", "sum")}
    for c in ("slope_mean", "cobertura"):
        if c in tabla.columns:
            agg[c] = (c, "first")
    por_su = tabla.groupby("uid", sort=False).agg(**agg)
    por_su["con_registro"] = por_su["n_registros"] > 0
    msg = (f"Slope units leídas de: {ruta} | identificador: "
           f"{col_id if col_id else 'geometría'} | {len(su)} filas, {len(por_su)} unidades")
    return por_su, msg


def resumen_slope_units(su: pd.DataFrame) -> list:
    a = su["area_ha"]
    p5, p25, p50, p75, p95 = cuantiles(a)
    out = [f"  Área de las {len(su)} slope units (ha): mediana {p50:.2f} | media {a.mean():.2f} | "
           f"p5 {p5:.2f} | p25 {p25:.2f} | p75 {p75:.2f} | p95 {p95:.2f} | mín {a.min():.2f} | máx {a.max():.2f}",
           f"  Área total de las slope units: {a.sum() / 100.0:.1f} km2 "
           f"({a.sum() / 100.0 / AREA_VALLE_KM2 * 100:.1f} % de los ~{AREA_VALLE_KM2:.0f} km2 del área metropolitana; "
           f"el resto es el terreno excluido por la regla de 10°)"]
    con, sin = su[su["con_registro"]], su[~su["con_registro"]]
    if len(con) == 0:
        return out + ["  El gpkg no marca registros del inventario: no hay comparación por tamaño.", ""]
    for nombre, sub in (("Con registros del inventario", con), ("Sin registros", sin)):
        q = cuantiles(sub["area_ha"])
        out.append(f"  {nombre}: {len(sub)} unidades | área mediana {q[2]:.2f} ha (p25 {q[1]:.2f}, p75 {q[3]:.2f})")
    out.append(f"  AUROC del área sola (unidades con registros frente a unidades sin registros): "
               f"{auroc(con['area_ha'], sin['area_ha']):.3f}")
    out.append("    (0.5 = el tamaño no separa; cuanto más lejos de 0.5, más pesa el tamaño)")
    cuartil = pd.qcut(a, 4, labels=["Q1 (pequeñas)", "Q2", "Q3", "Q4 (grandes)"], duplicates="drop")
    tasa = (su.groupby(cuartil, observed=True)["con_registro"].mean() * 100).round(2)
    out.append("  % de unidades con registros, por cuartil de área: "
               + " | ".join(f"{k} {v:.2f}" for k, v in tasa.items()))
    if "slope_mean" in su.columns:
        r = su[["area_ha", "slope_mean"]].corr(method="spearman").iloc[0, 1]
        out.append(f"  Correlación de Spearman entre el área y la pendiente media: {r:+.2f}")
    if "cobertura" in su.columns:
        cob = (su.assign(cobertura=su["cobertura"].fillna("sin dato")).groupby("cobertura")
               .agg(unidades=("area_ha", "size"), area_mediana_ha=("area_ha", "median"),
                    con_registros=("con_registro", "sum"))
               .sort_values("unidades", ascending=False).round({"area_mediana_ha": 2}))
        out.append("  Área mediana por cobertura:")
        out += ["    " + linea for linea in cob.to_string().splitlines()]
    out.append("")
    return out


# ------------------------------------------------------------
# Muestras de cada set
# ------------------------------------------------------------

def resumen_set(tag: str, carpeta: str, cfg: dict, su):
    """Líneas de texto de un set y, aparte, sus cifras para el resumen de la carta."""
    ruta = os.path.join(carpeta, f"{tag}_mc_muestras.csv.gz")
    if not os.path.isfile(ruta):
        return [f"{tag}: no encuentro {ruta}", ""], None
    d = pd.read_csv(ruta)
    faltan = [c for c in ("run_id", "si_no", "1d") if c not in d.columns]
    if faltan:
        return [f"{tag}: faltan las columnas {faltan}. Columnas: {list(d.columns)}", ""], None
    col_f = columna_fecha(d, cfg)
    d[col_f] = pd.to_datetime(d[col_f])
    d["si_no"] = d["si_no"].astype(int)
    d = d.dropna(subset=["1d"]).reset_index(drop=True)
    carta = {}

    # Los deslizamientos son los mismos en todas las corridas: se cuenta una sola.
    si = d[(d["si_no"] == 1) & (d["run_id"] == d["run_id"].min())]
    no = d[d["si_no"] == 0]                             # ausencias de todas las corridas

    out = [f"{tag}: {d['run_id'].nunique()} corridas | {len(si)} deslizamientos | "
           f"{len(no)} ausencias en total ({len(no) / d['run_id'].nunique():.0f} por corrida)"]

    tabla = pd.DataFrame({
        nombre: (pd.cut(sub["1d"].astype(float), CLASES_MM, labels=ETIQUETAS, right=False)
                 .value_counts(normalize=True).reindex(ETIQUETAS).fillna(0.0) * 100).round(1)
        for nombre, sub in (("deslizamientos_%", si), ("ausencias_%", no))})
    tabla.index.name = "mm"
    out.append("  Lluvia de 24 h por clases (mm):")
    out += ["    " + linea for linea in tabla.to_string().splitlines()]
    out.append(f"  Deslizamientos con {CORTE_MM:.0f} mm o más: {pct(si['1d'] >= CORTE_MM)} %")
    out.append(f"  Ausencias con menos de {CORTE_MM:.0f} mm:   {pct(no['1d'] < CORTE_MM)} %")
    out.append(f"  Mediana de 24 h: deslizamientos {si['1d'].median():.1f} mm | "
               f"ausencias {no['1d'].median():.1f} mm")
    auc_t = auroc_por_corrida(d, d["1d"].astype(float))
    out.append(f"  AUROC de la lluvia de 24 h sola (mediana entre corridas): {auc_t:.3f}")
    carta.update({
        "Ausencias con 10 a 20 mm en 24 h (%)": f"{float(tabla.loc['10-20', 'ausencias_%']):.1f}",
        "Ausencias con 20 a 30 mm en 24 h (%)": f"{float(tabla.loc['20-30', 'ausencias_%']):.1f}",
        f"Ausencias con menos de {CORTE_MM:.0f} mm en 24 h (%)": f"{pct(no['1d'] < CORTE_MM):.1f}",
        f"Deslizamientos con {CORTE_MM:.0f} mm o más en 24 h (%)": f"{pct(si['1d'] >= CORTE_MM):.1f}",
        "Mediana de 24 h, deslizamientos / ausencias (mm)": f"{si['1d'].median():.0f} / {no['1d'].median():.0f}",
        "AUROC de la lluvia de 24 h sola": f"{auc_t:.3f}",
    })

    # --- mayor 1: lluvia de los 30 días que preceden a las últimas 24 h (la LTR del artículo) ---
    col_p = columna_ltr(d, cfg)
    if col_p is not None:
        P = (d[col_p].astype(float) - d["1d"].astype(float)).clip(lower=0)
        p_si, p_no = P[si.index].dropna(), P[no.index].dropna()
        q_si, q_no = cuantiles(p_si, (0.25, 0.5, 0.75)), cuantiles(p_no, (0.25, 0.5, 0.75))
        auc_p = auroc_por_corrida(d, P)
        out.append(f"  Lluvia de los 30 días previos ({col_p} menos 1d), mm: deslizamientos mediana "
                   f"{q_si[1]:.0f} (p25 {q_si[0]:.0f}, p75 {q_si[2]:.0f}) | ausencias mediana "
                   f"{q_no[1]:.0f} (p25 {q_no[0]:.0f}, p75 {q_no[2]:.0f})")
        out.append(f"  AUROC de la lluvia de 30 días sola (mediana entre corridas): {auc_p:.3f}")
        carta["Mediana de 30 días previos, deslizamientos / ausencias (mm)"] = f"{q_si[1]:.0f} / {q_no[1]:.0f}"
        carta["AUROC de la lluvia de 30 días sola"] = f"{auc_p:.3f}"
    else:
        out.append("  Las muestras no traen la lluvia de 31 días: no hay lluvia de largo plazo.")

    # --- mayor 1: cuántas observaciones de cada clase hay en la parte de prueba ---
    col_parte, es_prueba = mascara_prueba(d)
    if col_parte is not None:
        cuenta = (d[es_prueba].groupby(["run_id", "si_no"]).size().unstack(fill_value=0)
                  .reindex(columns=[1, 0], fill_value=0))
        out.append(f"  Parte de prueba (columna {col_parte}), mediana por corrida: "
                   f"{cuenta[1].median():.0f} deslizamientos y {cuenta[0].median():.0f} ausencias "
                   f"(ausencias: de {cuenta[0].min()} a {cuenta[0].max()})")
        carta["Parte de prueba, deslizamientos / ausencias (mediana por corrida)"] = (
            f"{cuenta[1].median():.0f} / {cuenta[0].median():.0f}")
    else:
        out.append("  No encontré la columna que separa entrenamiento y prueba.")

    for nombre, sub in (("Deslizamientos", si), ("Ausencias", no)):
        anio = sub[col_f].dt.year
        out.append(f"  {nombre}: {pct(anio.between(2020, 2024))} % entre 2020 y 2024 | "
                   f"{pct(anio < 2020)} % antes de 2020 | de {anio.min()} a {anio.max()}")
        carta[f"{nombre} entre 2020 y 2024 (%)"] = f"{pct(anio.between(2020, 2024)):.1f}"
        carta[f"{nombre}: primer y último año"] = f"{anio.min()} a {anio.max()}"

    if tag in ("set_B", "set_C") and "cobertura" in d.columns:
        cob = pd.DataFrame({
            nombre: (sub["cobertura"].fillna("sin dato").value_counts(normalize=True) * 100).round(1)
            for nombre, sub in (("deslizamientos_%", si), ("ausencias_%", no))}).fillna(0.0)
        out.append("  Cobertura de cada clase:")
        out += ["    " + linea for linea in cob.to_string().splitlines()]

    # --- E7: distancia del centroide de la slope unit a su pluviómetro ---
    if "dist_pluv_m" in d.columns:
        partes = []
        for nombre, sub in (("deslizamientos", si), ("ausencias", no)):
            km = sub["dist_pluv_m"].dropna() / 1000.0
            if len(km):
                partes.append(f"{nombre} mediana {km.median():.2f} | p90 {km.quantile(0.9):.2f} | máx {km.max():.2f}")
        out.append("  Distancia al pluviómetro (km): " + " || ".join(partes))
        if "Codigo_pluvio" in d.columns:
            out.append(f"  Pluviómetros distintos: deslizamientos {si['Codigo_pluvio'].nunique()} | "
                       f"ausencias {no['Codigo_pluvio'].nunique()} | en total {d['Codigo_pluvio'].nunique()}")
    else:
        out.append("  Las muestras no traen dist_pluv_m: no hay distancia al pluviómetro.")

    # --- E3: área de la slope unit de cada observación ---
    if su is not None and "su_uid" in d.columns:
        area_si = clave_su(si["su_uid"]).map(su["area_ha"])
        area_no = clave_su(no["su_uid"]).map(su["area_ha"])
        sin_area = int(area_si.isna().sum() + area_no.isna().sum())
        linea = (f"  Área de la slope unit (ha): deslizamientos mediana {area_si.median():.2f} | "
                 f"ausencias mediana {area_no.median():.2f} | AUROC del área sola "
                 f"{auroc(area_si, area_no):.3f}")
        if tag == "set_A":
            linea += "  (en el set A las dos clases usan las mismas slope units)"
        out.append(linea)
        if sin_area:
            out.append(f"    Aviso: {sin_area} observaciones no encontraron su slope unit en el gpkg.")
    out.append("")
    return out, carta


def resumen_para_la_carta(cifras: dict) -> list:
    """Tabla con una columna por set y una fila por cifra que cita la carta."""
    if not cifras:
        return []
    filas = []
    for c in cifras.values():
        filas += [k for k in c if k not in filas]
    tabla = pd.DataFrame({tag: [c.get(k, "") for k in filas] for tag, c in cifras.items()}, index=filas)
    out = ["RESUMEN (una columna por set)"]
    out += ["  " + linea for linea in tabla.to_string().splitlines()]
    out.append("")
    return out


def main() -> None:
    cfg = cfg_de_mc_common()
    carpeta = carpeta_de_muestras(cfg)
    su, msg = leer_slope_units(cfg)
    lineas = [f"Muestras leídas de: {carpeta}", msg, ""]
    cifras = {}
    for tag in SETS:
        texto_set, carta = resumen_set(tag, carpeta, cfg, su)
        lineas += texto_set
        if carta:
            cifras[tag] = carta
    if su is not None:
        lineas.append("Slope units del gpkg (todas las unidades de análisis):")
        lineas += resumen_slope_units(su)
    lineas += resumen_para_la_carta(cifras)
    texto = "\n".join(lineas)
    print(texto)
    try:
        with open(os.path.join(carpeta, "check_muestras_RC2.txt"), "w", encoding="utf-8") as f:
            f.write(texto + "\n")
    except OSError as err:                              # carpeta de solo lectura: basta la pantalla
        print(f"(No pude guardar el archivo de texto: {err})")


if __name__ == "__main__":
    main()
