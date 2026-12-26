"""
fig01_study_area.py: map of the study area and the landslide inventory
======================================================================

Draws the three panels of the figure from files, with no web map service:
    (a) Colombia and its departments, Antioquia highlighted      (Natural Earth, public domain)
    (b) Antioquia and the Aburrá Valley                          (Natural Earth, public domain)
    (c) the Aburrá Valley: slope units with their outlines (modeled area), flat
        terrain without slope units (not modeled), river, landslide records, and an
        enlarged inset.

Design:
    - zoom lines: the two lines join the same corners of the box and of the inset
      (lower left with lower left, upper right with upper right);
    - the inset has its own scale: SCALE_INSET_KM;
    - modeled and non-modeled areas have different colors: gray relief for the slope
      units, COL_FLAT for the terrain without slope units, both in the legend;
    - no background map. The relief is a hillshade computed from the mean slope and
      the mean aspect of each slope unit (columns slope_mean, acos_mean and asin_mean
      of the GeoPackage), so nothing needs attribution except Natural Earth, which is
      public domain.

The outlines of the slope units are drawn in the main map and in the inset. In the main
map a unit measures about 0.2 mm (5 pixels at 600 dpi), so its outline is a hairline
(EDGE_MAIN) that reads as a fine mesh over the relief. Set its width to 0 to leave it out.

Inputs (edit CFG or pass them on the command line):
    --su         su_todas_con_inventario.gpkg, layer slope_units_cap5: one row per slope
                 unit and landslide record; columns su_id, mm_si, latitud, longitud,
                 slope_mean, acos_mean, asin_mean
    --amva       amva.geojson, boundary of the metropolitan area
    --rio        rio_aburra.gpkg, the Aburrá (Medellín) River
    --ne         folder with ne_10m_countries_nw_south_america.gpkg and
                 ne_10m_admin1_colombia.gpkg (data/natural_earth in this repository)
    --out        output folder; writes valle_aburra.png (and .pdf with --pdf)

The two Natural Earth files (naturalearthdata.com, public domain, scale 1:10m):
    countries    Natural Earth 4.1.0 as redistributed in the npm package world-atlas 2.0.2
                 (countries-10m.json), cut to north-western South America;
    admin1       states and provinces of Colombia as redistributed in the npm package
                 datamaps 0.5.10 (src/js/data/col.json).

Usage, from the code folder (the defaults point to ../data and ../figures):
    python fig01_study_area.py
    python fig01_study_area.py --su ../data/su_todas_con_inventario.gpkg --amva ../data/amva.geojson --rio ../data/rio_aburra.gpkg --ne ../data/natural_earth --out ../figures --pdf

Tested with Python 3.13, geopandas 1.2 and matplotlib 3.11, and with Python 3.8,
geopandas 0.13.2, shapely 2.0.4 and matplotlib 3.7.5 (with fiona 1.9.6; geopandas 0.13
does not work with fiona 1.10). The map is the same in both. The text is rendered
slightly differently, and with matplotlib 3.7 the legend box comes out about 0.3 mm
shorter.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Polygon, Rectangle
from pyproj import Geod

warnings.filterwarnings("ignore", category=UserWarning)
HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ settings
CFG = {
    "PATH_SU": str(HERE.parent / "data" / "su_todas_con_inventario.gpkg"),
    "LAYER_SU": "slope_units_cap5",
    "PATH_AMVA": str(HERE.parent / "data" / "amva.geojson"),
    "PATH_RIO": str(HERE.parent / "data" / "rio_aburra.gpkg"),
    "DIR_NE": str(HERE.parent / "data" / "natural_earth"),
    "OUT_DIR": str(HERE.parent / "figures"),
    "OUT_NAME": "valle_aburra",
    "DPI": 600,
}

# figure size, in millimeters (full text width of the journal)
FIG_W, FIG_H = 175.0, 119.0
MARGIN = 0.8                # outer margin and gap between panels
W_C, H_A = 110.5, 64.0      # width of panel (c); height of panel (a)

# geographic windows: center (lon, lat) and height in degrees; the width follows
# from the shape of each panel, so the map scale is the same in x and y
WIN_A = (-73.30, 4.25, 17.7)
WIN_B = (-75.50, 7.15, 3.95)
WIN_C_PAD = 0.012           # padding around the valley in panel (c), degrees
INSET_CENTER = (-75.5605, 6.2265)   # center of the enlarged area (lon, lat)
INSET_HEIGHT = 0.027        # its height, degrees of latitude (about 3 km)
INSET_BOX = (0.530, 0.022, 0.455, 0.335)   # inset position inside panel (c): x0, y0, w, h

SCALE_MAIN_KM = (5, 10)     # main scale bar: one division and total length
SCALE_INSET_KM = (0.5, 1.0)

# illumination of the hillshade (the usual north-west light)
SUN_AZIMUTH, SUN_ALTITUDE = 315.0, 45.0

# colors
COL_SEA = "#e6eef4"
COL_LAND = "#f4f4f2"
COL_DEPT = "#dcdcda"
COL_FOCUS = "#4d4d4d"       # Antioquia in (a), the valley in (b)
COL_FLAT = "#e9c46a"        # terrain without slope units (not modeled)
COL_RIVER = "#1f78b4"
COL_SLIDE = "#d7191c"
GRAY_RAMP = ("#7d7d7d", "#f7f7f7")   # shadow and light of the slope units
# outline of the slope units. The main map has 61,073 units of about 0.2 mm, so a
# thicker or darker line would cover the relief.
EDGE_MAIN = ("#000000", 0.20, 0.12)      # main map: color, opacity, width in points
EDGE_INSET = ("#3c3c3c", 0.30)           # inset: color, width in points
FONT = "DejaVu Sans"
FS = 7.0                    # base font size, points

GEOD = Geod(ellps="WGS84")
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]


# ------------------------------------------------------------------ helpers
def union(geoseries):
    """Union of a GeoSeries, with the old and the new geopandas API."""
    return geoseries.union_all() if hasattr(geoseries, "union_all") else geoseries.unary_union


def window(cx, cy, height_deg, w_mm, h_mm):
    """Lon/lat window centered on (cx, cy) whose shape matches a panel of w_mm x h_mm.

    The width follows from the length of one degree of longitude and of latitude at
    the center (WGS84), so one kilometer measures the same along x and along y.
    """
    km_lat = GEOD.line_length([cx, cx], [cy - 0.5, cy + 0.5]) / 1000.0
    km_lon = GEOD.line_length([cx - 0.5, cx + 0.5], [cy, cy]) / 1000.0
    width_deg = height_deg * (w_mm / h_mm) * km_lat / km_lon
    return cx - width_deg / 2, cx + width_deg / 2, cy - height_deg / 2, cy + height_deg / 2


def dms(value, hemi_pos, hemi_neg, minutes=True):
    """6.2 -> 6°12′N ; -75.6 -> 75°36′W."""
    hemi = "" if abs(value) < 1e-9 else (hemi_pos if value > 0 else hemi_neg)
    v = abs(value)
    d = int(np.floor(v + 1e-9))
    m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}\u00b0{m:02d}\u2032{hemi}" if minutes else f"{d}\u00b0{hemi}"


def frame(ax, ext):
    """Fixed window, no default ticks, a thin black frame."""
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("auto")           # the window already has the shape of the panel
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
        sp.set_color("black")
        sp.set_zorder(20)


def graticule(ax, ext, lons, lats, minutes, lon_side="top", lat_side="right",
              minor_lons=(), minor_lats=(), fs=FS):
    """Tick marks on the frame and labels inside it."""
    x0, x1, y0, y1 = ext
    tx, ty = 0.012 * (x1 - x0), 0.012 * (y1 - y0) * (ax.bbox.width / ax.bbox.height)
    ybase, ysign, va = (y1, -1, "top") if lon_side == "top" else (y0, 1, "bottom")
    xbase, xsign, ha = (x1, -1, "right") if lat_side == "right" else (x0, 1, "left")
    for lon in list(lons) + list(minor_lons):
        if x0 < lon < x1:
            k = 1.0 if lon in lons else 0.55
            ax.plot([lon, lon], [ybase, ybase + ysign * ty * k], color="black", lw=0.7, zorder=21,
                    solid_capstyle="butt")
    for lat in list(lats) + list(minor_lats):
        if y0 < lat < y1:
            k = 1.0 if lat in lats else 0.55
            ax.plot([xbase, xbase + xsign * tx * k], [lat, lat], color="black", lw=0.7, zorder=21,
                    solid_capstyle="butt")
    for lon in lons:
        if x0 < lon < x1:
            ax.text(lon, ybase + ysign * ty * 1.5, dms(lon, "E", "W", minutes), ha="center", va=va,
                    fontsize=fs, zorder=22, path_effects=HALO)
    for lat in lats:
        if y0 < lat < y1:
            ax.text(xbase + xsign * tx * 1.5, lat, dms(lat, "N", "S", minutes), ha=ha, va="center",
                    fontsize=fs, zorder=22, path_effects=HALO)


def panel_label(ax, text, y=0.972):
    ax.text(0.025, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=FS + 1.5,
            fontweight="bold", zorder=25, path_effects=HALO)


def scale_bar(ax, lon0, lat0, step_km, total_km, height_deg, fs=FS, unit="km", box=False):
    """Scale bar with alternating divisions, drawn from (lon0, lat0) to the east.

    Lengths are geodesic (WGS84), so the bar is exact at its own latitude.
    """
    n = int(round(total_km / step_km))
    edges = [GEOD.fwd(lon0, lat0, 90.0, 1000.0 * step_km * i)[0] for i in range(n + 1)]
    if box:             # white plate under the bar, for the inset
        px = 0.16 * (edges[-1] - edges[0])
        ax.add_patch(Rectangle((edges[0] - px, lat0 - 1.0 * height_deg), (edges[-1] - edges[0]) + 3.3 * px,
                               5.6 * height_deg, facecolor="white", edgecolor="0.45", linewidth=0.5,
                               alpha=0.92, zorder=22))
    for i in range(n):
        ax.add_patch(Rectangle((edges[i], lat0), edges[i + 1] - edges[i], height_deg,
                               facecolor="black" if i % 2 == 0 else "white", edgecolor="black",
                               linewidth=0.6, zorder=23))
    for i, x in enumerate(edges):       # a number above each division, the unit after the last one
        num = f"{step_km * i:g}"
        ax.text(x, lat0 + height_deg * 1.45, num, ha="center", va="bottom", fontsize=fs, zorder=23,
                path_effects=HALO)
    ax.annotate(unit, xy=(edges[-1], lat0 + height_deg * 1.45), xytext=(0.32 * fs * len(num) + 1.5, 0),
                textcoords="offset points", ha="left", va="bottom", fontsize=fs, zorder=23,
                path_effects=HALO)
    return edges[0], edges[-1]


def north_arrow(ax, x, y, size):
    """A plain north arrow at axes-fraction position (x, y); size in axes fraction of height."""
    w = size * 0.42 * (ax.bbox.height / ax.bbox.width)
    left = Polygon([(x, y + size), (x - w, y), (x, y + size * 0.28)], closed=True, transform=ax.transAxes,
                   facecolor="black", edgecolor="black", linewidth=0.5, zorder=24)
    right = Polygon([(x, y + size), (x + w, y), (x, y + size * 0.28)], closed=True, transform=ax.transAxes,
                    facecolor="white", edgecolor="black", linewidth=0.5, zorder=24)
    ax.add_patch(left)
    ax.add_patch(right)
    ax.text(x, y + size * 1.08, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=FS + 1,
            fontweight="bold", zorder=24, path_effects=HALO)


def unit_hillshade(slope_deg, cos_aspect, sin_aspect):
    """Hillshade of each slope unit from its mean slope and mean aspect.

    cos_aspect and sin_aspect are the means of cos(aspect) and sin(aspect) of the cells
    of the unit, with the aspect clockwise from north (acos_mean and asin_mean), so
    their length already shrinks where the aspect varies inside the unit.
    """
    zen = np.radians(90.0 - SUN_ALTITUDE)
    az = np.radians(SUN_AZIMUTH)
    s = np.radians(slope_deg)
    return np.cos(zen) * np.cos(s) + np.sin(zen) * np.sin(s) * (np.cos(az) * cos_aspect + np.sin(az) * sin_aspect)


# ------------------------------------------------------------------ data
def load(cfg):
    g = gpd.read_file(cfg["PATH_SU"], layer=cfg["LAYER_SU"])
    need = ["su_id", "mm_si", "latitud", "longitud", "slope_mean", "acos_mean", "asin_mean"]
    missing = [c for c in need if c not in g.columns]
    if missing:
        raise KeyError(f"Columns missing in the slope-unit layer: {missing}")
    if g.crs is None:
        raise ValueError("The slope-unit layer has no CRS.")

    ev = g[g["mm_si"] == 1]
    slides = gpd.GeoDataFrame({"su_id": ev["su_id"].to_numpy()},
                              geometry=gpd.points_from_xy(ev["longitud"], ev["latitud"]), crs="EPSG:4326")
    su = g.drop_duplicates("su_id")[["su_id", "slope_mean", "acos_mean", "asin_mean", "geometry"]].copy()
    su["hs"] = unit_hillshade(su["slope_mean"].to_numpy(), su["acos_mean"].to_numpy(), su["asin_mean"].to_numpy())

    amva_m = gpd.read_file(cfg["PATH_AMVA"]).to_crs(su.crs)
    amva_poly = union(amva_m.geometry)
    su_union = union(su.geometry)
    flat = amva_poly.difference(su_union)              # terrain without slope units
    stats = {
        "n_su": len(su), "n_slides": len(slides),
        "amva_km2": amva_poly.area / 1e6, "su_km2": su_union.area / 1e6,
        "flat_km2": flat.area / 1e6, "flat_pct": 100.0 * flat.area / amva_poly.area,
        "slides_in_su": int(slides.to_crs(su.crs).within(su_union).sum()),
    }
    su_ll = su.copy()
    su_ll["geometry"] = su_ll.geometry.simplify(2.0, preserve_topology=True)   # drawing only
    su_ll = su_ll.to_crs("EPSG:4326")
    data = {
        "su": su_ll, "slides": slides,
        "amva": gpd.GeoSeries([amva_poly], crs=su.crs).to_crs("EPSG:4326"),
        "rio": gpd.read_file(cfg["PATH_RIO"]).to_crs("EPSG:4326"),
        "countries": gpd.read_file(Path(cfg["DIR_NE"]) / "ne_10m_countries_nw_south_america.gpkg"),
        "admin1": gpd.read_file(Path(cfg["DIR_NE"]) / "ne_10m_admin1_colombia.gpkg"),
        "stats": stats,
    }
    return data


# ------------------------------------------------------------------ panels
# names shown in panel (a): text, lon, lat, kind
PLACE_NAMES = [
    ("Caribbean\nSea", -76.4, 11.45, "sea"), ("Pacific\nOcean", -80.2, 3.6, "sea"),
    ("Panama", -80.3, 8.65, "land"), ("Venezuela", -67.6, 7.6, "land"), ("Brazil", -67.3, -1.4, "land"),
    ("Peru", -75.7, -2.95, "land"), ("Ecuador", -78.4, -1.45, "land"),
]


def draw_locator(ax, ext, data, focus, label, lons, lats, minor_lons=(), minor_lats=(), names=False):
    """Panels (a) and (b): countries, departments and the highlighted area."""
    ax.set_facecolor(COL_SEA)
    countries, admin1 = data["countries"], data["admin1"]
    countries.plot(ax=ax, color=COL_LAND, edgecolor="#8f8f8f", linewidth=0.35, zorder=1)
    admin1.plot(ax=ax, color=COL_DEPT, edgecolor="white", linewidth=0.35, zorder=2)
    countries[countries["name"] == "Colombia"].boundary.plot(ax=ax, color="#5a5a5a", linewidth=0.6, zorder=3)
    antioquia = admin1[admin1["name"] == "Antioquia"]
    if focus == "antioquia":
        antioquia.plot(ax=ax, color=COL_FOCUS, edgecolor="black", linewidth=0.6, zorder=4)
    else:
        antioquia.plot(ax=ax, color="#c9c9c7", edgecolor="black", linewidth=0.8, zorder=4)
        data["amva"].plot(ax=ax, color=COL_FOCUS, edgecolor="black", linewidth=0.5, zorder=5)
    if names:
        for text, lon, lat, kind in PLACE_NAMES:
            ax.text(lon, lat, text, ha="center", va="center", fontsize=FS - 1.6, style="italic",
                    color="#5b7f99" if kind == "sea" else "#7a7a7a", linespacing=0.95, zorder=6)
    frame(ax, ext)
    graticule(ax, ext, lons, lats, minutes=False, lon_side="bottom", lat_side="right",
              minor_lons=minor_lons, minor_lats=minor_lats, fs=FS - 0.5)
    panel_label(ax, label)


def draw_units(ax, su, cmap, vmin, vmax, inset):
    """Slope units shaded by their hillshade, with their outline.

    In the inset the outline is the edge of each polygon. In the main map the fill is
    stroked in its own color, so that no seam shows between neighbors, and the outline
    goes on top as a second, semi-transparent layer.
    """
    if inset:
        su.plot(ax=ax, column="hs", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor=EDGE_INSET[0],
                linewidth=EDGE_INSET[1], zorder=2, rasterized=True)
        return
    su.plot(ax=ax, column="hs", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="face", linewidth=0.12,
            zorder=2, rasterized=True)
    color, opacity, width = EDGE_MAIN
    if width > 0:
        su.plot(ax=ax, facecolor="none", edgecolor=color, alpha=opacity, linewidth=width,
                zorder=2.5, rasterized=True)


def draw_valley(ax, ext, data):
    """Panel (c)."""
    su, slides, amva, rio = data["su"], data["slides"], data["amva"], data["rio"]
    cmap = LinearSegmentedColormap.from_list("unit_relief", GRAY_RAMP)
    vmin, vmax = np.percentile(su["hs"], [2, 98])

    ax.set_facecolor("white")
    amva.plot(ax=ax, color=COL_FLAT, edgecolor="none", zorder=1)       # shows where no slope unit covers it
    draw_units(ax, su, cmap, vmin, vmax, inset=False)
    rio.plot(ax=ax, color="white", linewidth=2.0, zorder=3)
    rio.plot(ax=ax, color=COL_RIVER, linewidth=1.2, zorder=4)
    amva.boundary.plot(ax=ax, color="black", linewidth=0.9, zorder=5)
    slides.plot(ax=ax, color=COL_SLIDE, edgecolor="white", linewidth=0.35, markersize=9, zorder=6)
    frame(ax, ext)
    graticule(ax, ext, lons=[-75.6, -75.4], lats=[6.2, 6.4], minutes=True,
              minor_lons=[-75.7, -75.5, -75.3], minor_lats=[6.0, 6.1, 6.3, 6.5])
    panel_label(ax, "(c) Aburr\u00e1 Valley", y=0.930)
    north_arrow(ax, 0.070, 0.795, 0.062)

    # main scale bar, at the bottom, between the valley and the inset
    x0, x1, y0, y1 = ext
    scale_bar(ax, x0 + 0.271 * (x1 - x0), y0 + 0.028 * (y1 - y0), SCALE_MAIN_KM[0], SCALE_MAIN_KM[1],
              0.011 * (y1 - y0))

    # ---- enlarged area: box, inset and the two lines that join them
    w_mm = W_C * INSET_BOX[2]
    h_mm = (FIG_H - 2 * MARGIN) * INSET_BOX[3]
    zx0, zx1, zy0, zy1 = window(INSET_CENTER[0], INSET_CENTER[1], INSET_HEIGHT, w_mm, h_mm)
    axin = ax.inset_axes(INSET_BOX)
    axin.set_facecolor("white")
    sub = su.cx[zx0:zx1, zy0:zy1]
    amva.plot(ax=axin, color=COL_FLAT, edgecolor="none", zorder=1)
    draw_units(axin, sub, cmap, vmin, vmax, inset=True)
    rio.plot(ax=axin, color="white", linewidth=3.2, zorder=3)
    rio.plot(ax=axin, color=COL_RIVER, linewidth=2.0, zorder=4)
    slides.cx[zx0:zx1, zy0:zy1].plot(ax=axin, color=COL_SLIDE, edgecolor="white", linewidth=0.5,
                                    markersize=22, zorder=6)
    frame(axin, (zx0, zx1, zy0, zy1))
    for sp in axin.spines.values():
        sp.set_linewidth(1.0)
    scale_bar(axin, zx0 + 0.065 * (zx1 - zx0), zy0 + 0.060 * (zy1 - zy0), SCALE_INSET_KM[0],
              SCALE_INSET_KM[1], 0.022 * (zy1 - zy0), fs=FS - 0.5, box=True)

    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="black",
                           linewidth=1.0, zorder=8))
    # same corner of the box and of the inset: lower left with lower left, upper right with upper right
    for (bx, by), (ix, iy) in (((zx0, zy0), (0.0, 0.0)), ((zx1, zy1), (1.0, 1.0))):
        ax.add_artist(ConnectionPatch(xyA=(bx, by), coordsA=ax.transData, xyB=(ix, iy),
                                      coordsB=axin.transAxes, color="black", linewidth=0.8, zorder=7))

    # ---- legend
    st = data["stats"]
    handles = [
        Patch(facecolor="#bdbdbd", edgecolor="#3c3c3c", linewidth=0.4, label="Slope units (modeled)"),
        Patch(facecolor=COL_FLAT, edgecolor="#8a7a3a", linewidth=0.4, label="Flat terrain (not modeled)"),
        Line2D([0], [0], color="black", linewidth=0.9, label="Metropolitan area"),
        Line2D([0], [0], color=COL_RIVER, linewidth=1.3, label="Aburr\u00e1 River"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_SLIDE, markeredgecolor="white",
               markeredgewidth=0.4, markersize=4.2, label=f"Landslide ($n$ = {st['n_slides']})"),
    ]
    leg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.465), fontsize=FS - 0.4,
                    frameon=True, framealpha=0.95, edgecolor="0.45", borderpad=0.55, handlelength=1.4,
                    labelspacing=0.42, handletextpad=0.6)
    leg.get_frame().set_linewidth(0.6)
    leg.set_zorder(26)
    return axin


# ------------------------------------------------------------------ figure
def build(cfg, pdf=False):
    plt.rcParams.update({"font.family": FONT, "font.size": FS, "pdf.fonttype": 42})
    data = load(cfg)
    st = data["stats"]
    print(f"Slope units         : {st['n_su']:,} ({st['su_km2']:,.1f} km2)")
    print(f"Metropolitan area   : {st['amva_km2']:,.1f} km2")
    print(f"Without slope units : {st['flat_km2']:,.1f} km2 ({st['flat_pct']:.1f} % of the metropolitan area)")
    print(f"Landslide records   : {st['n_slides']} ({st['slides_in_su']} inside a slope unit)")

    fig = plt.figure(figsize=(FIG_W / 25.4, FIG_H / 25.4))
    h_c = FIG_H - 2 * MARGIN
    w_l = FIG_W - W_C - 3 * MARGIN
    h_b = h_c - H_A - MARGIN

    def axes_mm(x, y, w, h):
        return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])

    ax_a = axes_mm(MARGIN, MARGIN + h_b + MARGIN, w_l, H_A)
    ax_b = axes_mm(MARGIN, MARGIN, w_l, h_b)
    ax_c = axes_mm(2 * MARGIN + w_l, MARGIN, W_C, h_c)

    draw_locator(ax_a, window(WIN_A[0], WIN_A[1], WIN_A[2], w_l, H_A), data, "antioquia", "(a) Colombia",
                 lons=[-78, -72, -66], lats=[0, 5, 10], names=True)
    draw_locator(ax_b, window(WIN_B[0], WIN_B[1], WIN_B[2], w_l, h_b), data, "valley", "(b) Antioquia",
                 lons=[-77, -76, -75, -74], lats=[6, 7, 8])

    b = data["amva"].total_bounds
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    draw_valley(ax_c, window(cx, cy, (b[3] - b[1]) + 2 * WIN_C_PAD, W_C, h_c), data)

    out_dir = Path(cfg["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{cfg['OUT_NAME']}.png"
    fig.savefig(png, dpi=cfg["DPI"])
    print("Saved:", png)
    if pdf:
        fig.savefig(out_dir / f"{cfg['OUT_NAME']}.pdf", dpi=cfg["DPI"])
        print("Saved:", out_dir / f"{cfg['OUT_NAME']}.pdf")
    plt.close(fig)
    return st


def main():
    ap = argparse.ArgumentParser(description="Figure 1: study area and landslide inventory.")
    ap.add_argument("--su", default=CFG["PATH_SU"])
    ap.add_argument("--layer", default=CFG["LAYER_SU"])
    ap.add_argument("--amva", default=CFG["PATH_AMVA"])
    ap.add_argument("--rio", default=CFG["PATH_RIO"])
    ap.add_argument("--ne", default=CFG["DIR_NE"])
    ap.add_argument("--out", default=CFG["OUT_DIR"])
    ap.add_argument("--name", default=CFG["OUT_NAME"])
    ap.add_argument("--dpi", type=int, default=CFG["DPI"])
    ap.add_argument("--pdf", action="store_true", help="also save a PDF")
    a = ap.parse_args()
    cfg = dict(CFG, PATH_SU=a.su, LAYER_SU=a.layer, PATH_AMVA=a.amva, PATH_RIO=a.rio, DIR_NE=a.ne,
               OUT_DIR=a.out, OUT_NAME=a.name, DPI=a.dpi)
    build(cfg, pdf=a.pdf)


if __name__ == "__main__":
    main()
