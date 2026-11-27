"""Linda ("Landgebruik Vlaanderen") Source adapter: inventory, live reads.

Public interface: ``fetch_raw`` (ensure a verified raw store, thin call into
``bandstack.rawstore``), ``ensure_aligned`` (derive → verify → Provenance
Record in one call), ``sealed_water_mask`` (the modelling-domain rule over
the aligned fraction bands), and ``majority_class`` (a notebook
visualization aid, deliberately not an aligned band).

Linda is Flanders' actual-land-use raster: one band, one state year, whose
cell *values* are categorical class codes (1–19) with the legend published
as an SLD style — there are no per-property bands and nothing to decode.
Alignment therefore never warps: the raw store sits on the 10 m master
grid's lattice, and the fold onto the 200 m Bandstack grid is an exact
integer aggregation (20:1) — fractions as subcell counts renormalized over
classified area, distances as block means of the 10 m distance transform,
context bands as boxcar means of the fractions.

Raw store bounding policy: the ADR-0005 window is the target-grid extent
padded 500 m and clamped to what the source publishes — VPO trimmed the
2025 raster to the Flemish Region bbox, which publishes *less* than the
padded window on the west, east and south. The clamped window therefore
covers the full published raster, so the raw store is the whole file: every
pixel is real published data and no polygon mask is applied at fetch time.

Access route: a whole-file download of the published GeoTIFF. The
distribution platform serves no HTTP Range requests (so no windowed
``/vsicurl`` reads), the WCS GetCoverage endpoint is broken (subset-parser
bug, 78 MB output cap) and answers are rate-limited — one download per
run, cached in a process-local temporary file that both the fetch and the
gate's live read use. The server exposes no ``Last-Modified``/ETag on the
version-pinned filename, so the distribution vintage is the sha256 of the
download: identical bytes under the same name must reproduce it, and any
drift fails the fraction gate.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform
from scipy import ndimage as ndi
from scipy.special import xlogy

from bandstack.grid import GridSpec, from_preset
from bandstack.rawstore import ensure, window_outward

STATE_YEAR = 2025
LAYER = "lu_landgebruik_vlaa_2025_v3"

DATAPLATFORM_URL = "https://dataplatform.omgeving.vlaanderen.be/public/mercatornet"
DOWNLOAD_URL = f"{DATAPLATFORM_URL}/{LAYER}/{LAYER}?format=tiff"

WMS_URL = "https://www.mercator.vlaanderen.be/raadpleegdienstenmercatorpubliek/ows"
GETSTYLES_URL = (
    f"{WMS_URL}?service=WMS&version=1.1.1&request=GetStyles&layers=lu:{LAYER}&sldver=1.0.0"
)

LAMBERT72 = CRS.from_epsg(31370)
NODATA = -9999
RES_M = 10.0
PAD_M = 500.0

# The published 2025 v3 grid, pinned: the fetch asserts the download sits
# exactly on it (VPO trimmed this raster to the Flemish Region bbox; the
# 2022 state carried the wider house grid, origin (18 000, 248 000)).
PUBLISHED_BOUNDS = (22000.0, 153000.0, 259000.0, 245000.0)

# Class legend as published in the source's SLD style (verified against the
# live WMS GetStyles at every fetch). code -> (label, color).
CLASSES: dict[int, tuple[str, str]] = {
    1: ("Huizen en tuinen", "#ff0000"),
    2: ("Industrie", "#8400a8"),
    3: ("Commerciële doeleinden", "#ff00c5"),
    4: ("Diensten", "#002673"),
    5: ("Transportinfrastructuur", "#686868"),
    6: ("Recreatie", "#ffaa00"),
    7: ("Landbouwgebouwen en -infrastructuur", "#a87000"),
    8: ("Overige bebouwde terreinen", "#cccccc"),
    9: ("Overige onbebouwde terreinen", "#828282"),
    10: ("Actieve groeves", "#dfe6a9"),
    11: ("Luchthavens", "#df73ff"),
    12: ("Bos", "#267300"),
    13: ("Akker", "#ffffbe"),
    14: ("Grasland in landbouwgebruik", "#a3ff73"),
    15: ("Struikgewas", "#897044"),
    16: ("Braakliggend en duinen", "#ffd37f"),
    17: ("Water", "#005ce6"),
    18: ("Moeras", "#00a884"),
    19: ("Overige graslanden", "#82ca5b"),
}

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw" / "linda"
ALIGNED_DIR = REPO_ROOT / "data" / "aligned" / "linda"
ALIGNED_NAME = "linda_lambert72_200m.tif"

# The 19 legend classes partitioned into the ten fraction bands: a complete
# partition, so the bands sum to 1 exactly wherever a cell has fractions.
# frac_sealed is a land-use proxy (whole cadastral parcels, gardens
# included), not literal imperviousness.
FRACTION_GROUPS: dict[str, tuple[int, ...]] = {
    "frac_forest": (12,),
    "frac_crop": (13,),
    "frac_agri_grass": (14,),
    "frac_shrub": (15,),
    "frac_bare_dune": (16,),
    "frac_marsh": (18,),
    "frac_other_grass": (19,),
    "frac_recreation": (6,),
    "frac_sealed": (1, 2, 3, 4, 5, 7, 8, 9, 10, 11),
    "frac_water": (17,),
}

# Distance targets: each band groups stressors sharing one spatial response
# scale, because one distance field can express only one decay length.
# Class 7 (farmyards) stays out of every target: near-ubiquitous, no
# gradient.
DISTANCE_GROUPS: dict[str, tuple[int, ...]] = {
    "dist_forest": (12,),
    "dist_water": (17,),
    "dist_marsh": (18,),
    "dist_transport": (5,),
    "dist_urban": (1, 3, 4, 9),
    "dist_industry": (2, 10),
    "dist_airport": (11,),
}

# Context bands: (band, source fraction band, radius in 200 m cells) —
# 5 cells = 1 km, 10 = 2 km exactly, so the box kernels stay integer.
CONTEXT_BANDS: tuple[tuple[str, str, int], ...] = (
    ("frac_forest_1km", "frac_forest", 5),
    ("frac_forest_2km", "frac_forest", 10),
    ("frac_sealed_1km", "frac_sealed", 5),
    ("frac_water_1km", "frac_water", 5),
)

SHANNON_BAND = "shannon"
BANDS: list[str] = [
    *FRACTION_GROUPS,
    *DISTANCE_GROUPS,
    *(name for name, _, _ in CONTEXT_BANDS),
    SHANNON_BAND,
]

# A cell with a smaller classified share carries NaN fractions and leaves
# the modelling domain via the all-finite rule.
CLASSIFIED_FLOOR = 0.5
UNGROUPED = len(FRACTION_GROUPS)
_WATER = list(FRACTION_GROUPS).index("frac_water")
_SEALED = list(FRACTION_GROUPS).index("frac_sealed")

_LUT = np.zeros(max(CLASSES) + 1, dtype=np.uint8)
for _g, _codes in enumerate(FRACTION_GROUPS.values()):
    _LUT[list(_codes)] = _g

# In-Study-Area anchors for the align-time fraction recount (Brussels is
# outside the Study Area).
CITIES: dict[str, tuple[float, float]] = {
    "Leuven": (4.70, 50.88),
    "Ghent": (3.72, 51.05),
    "Antwerp": (4.40, 51.22),
    "Bruges": (3.22, 51.21),
    "Hasselt": (5.34, 50.93),
}


def required_bounds(
    grid: GridSpec,
    *,
    pad_m: float = PAD_M,
    published_bounds: tuple[float, float, float, float] = PUBLISHED_BOUNDS,
) -> tuple[float, float, float, float]:
    """The ADR-0005 fetch window for Linda: the target-grid extent padded
    ``pad_m``, clamped to what the source publishes (Linda 2025 publishes
    less than the padded window, and a fetch must not treat the unpublished
    margin as a coverage error)."""
    w, s, e, n = grid.bounds
    pw, ps, pe, pn = published_bounds
    req = (max(w - pad_m, pw), max(s - pad_m, ps), min(e + pad_m, pe), min(n + pad_m, pn))
    if not (req[0] < req[2] and req[1] < req[3]):
        raise ValueError(
            f"grid extent {grid.bounds} does not reach the published raster {published_bounds}"
        )
    return req


def parse_sld(xml: str) -> dict[int, tuple[str, str]]:
    """Extract the class legend (code -> (label, color)) from the source's
    SLD style document."""
    entries: dict[int, tuple[str, str]] = {}
    for e in ET.fromstring(xml).iter("{http://www.opengis.net/sld}ColorMapEntry"):
        entries[int(e.get("quantity"))] = (e.get("label"), e.get("color", "").lower())
    return entries


def live_legend(attempts: int = 3, delay_s: float = 10.0) -> dict[int, tuple[str, str]]:
    """The legend as currently served by the publisher's WMS GetStyles. The
    OWS endpoint is intermittently unavailable (503/timeout observed); retry
    a few times before failing the fetch."""
    req = urllib.request.Request(GETSTYLES_URL, headers={"User-Agent": "bandstack/0.1"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return parse_sld(resp.read().decode())
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"legend fetch failed ({exc}); retry {attempt}/{attempts - 1} in {delay_s:g}s")
            time.sleep(delay_s)
    raise AssertionError("unreachable")


def verify_legend() -> None:
    """Fail loudly unless the transcribed legend matches the publisher's
    live style: the class codes are the raw values, so a drifted legend
    would silently mislabel every downstream product."""
    live = live_legend()
    if live != CLASSES:
        raise RuntimeError(
            f"Linda legend drifted from the publisher's live SLD: {live} vs transcribed {CLASSES}"
        )
    print(f"legend verified against live SLD: {len(CLASSES)} classes")


_TMP_DIR: tempfile.TemporaryDirectory | None = None
_DOWNLOAD_CACHE: dict[str, tuple[Path, str]] = {}


def _cached_download() -> tuple[Path, str]:
    """The published GeoTIFF downloaded once per process, with its sha256.

    No Range support on the platform, so windowed reads are impossible —
    every reader (fetch, gate, vintage) shares this one download.
    """
    if DOWNLOAD_URL in _DOWNLOAD_CACHE:
        return _DOWNLOAD_CACHE[DOWNLOAD_URL]

    global _TMP_DIR
    _TMP_DIR = tempfile.TemporaryDirectory(prefix="linda_")
    path = Path(_TMP_DIR.name) / f"{LAYER}.tiff"
    digest = hashlib.sha256()
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "bandstack/0.1"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(path, "wb") as f:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            digest.update(chunk)
            f.write(chunk)
    _DOWNLOAD_CACHE[DOWNLOAD_URL] = (path, digest.hexdigest())
    return _DOWNLOAD_CACHE[DOWNLOAD_URL]


def vintage() -> str | None:
    """Distribution vintage = sha256 of the published GeoTIFF download. The
    version-pinned name must serve identical bytes forever; a changed hash
    under the same name is drift and fails the fraction gate."""
    try:
        return _cached_download()[1]
    except OSError as exc:
        print(f"warning: could not hash the published file: {exc}")
        return None


def _assert_published_grid(
    ds: rasterio.DatasetReader, bounds: tuple[float, float, float, float]
) -> None:
    """The download must sit exactly on the pinned native grid."""
    if (
        ds.crs != LAMBERT72
        or ds.res != (RES_M, RES_M)
        or tuple(round(v, 6) for v in ds.bounds) != tuple(round(v, 6) for v in bounds)
    ):
        raise RuntimeError(
            f"{LAYER}: download grid changed — crs {ds.crs}, res {ds.res}, "
            f"bounds {tuple(ds.bounds)} (expected EPSG:31370, {RES_M:g} m, {bounds})"
        )


def fetch_raw(
    grid: GridSpec,
    *,
    raw_dir: Path | None = None,
    published_bounds: tuple[float, float, float, float] | None = None,
    force: bool = False,
) -> list[str]:
    """Ensure the Linda raw store covers ``grid`` and passes the fetch gate.

    Thin adapter over ``rawstore.ensure``: the generic process (idempotent
    fetch, gate, fraction gate, Provenance Record) lives there; everything
    here is Linda — the legend check against the live SLD, one whole-file
    download per run shared by fetch and gate, and the class-code assert.
    Returns the list of layers (re)written.
    """
    verify_legend()
    pub = PUBLISHED_BOUNDS if published_bounds is None else published_bounds
    req = required_bounds(grid, published_bounds=pub)

    def fetch_one(layer: str) -> tuple[np.ndarray, dict]:
        path, _ = _cached_download()
        with rasterio.open(path) as src:
            _assert_published_grid(src, pub)
            win = window_outward(src.transform, req)
            arr = src.read(1, window=win)
            profile = dict(
                driver="GTiff",
                height=arr.shape[0],
                width=arr.shape[1],
                count=1,
                dtype="int32",
                crs=src.crs,
                transform=src.window_transform(win),
                nodata=NODATA,
                compress="deflate",
            )
        observed = set(np.unique(arr).tolist()) - {NODATA}
        unknown = observed - set(CLASSES)
        if unknown:
            raise RuntimeError(
                f"{layer}: unexpected class codes {sorted(unknown)} (legend: 1–{max(CLASSES)})"
            )
        return arr, profile

    with rasterio.open(_cached_download()[0]) as src:
        win = window_outward(src.transform, req)
        print(
            f"raw window ≈{int(win.width)}×{int(win.height)} px of the published "
            f"{src.width}×{src.height} (whole published raster; padded window clamped "
            "to what the source publishes)"
        )

    return ensure(
        layers=[LAYER],
        raw_dir=raw_dir if raw_dir is not None else RAW_DIR,
        required_bounds=req,
        fetch_one=fetch_one,
        nodata=NODATA,
        vintage=vintage,
        bounds_key="window_bounds_l72",
        force=force,
        record=dict(
            source=(
                f"Landgebruik - Vlaanderen - toestand {STATE_YEAR} v3 "
                "(Departement Omgeving, MercatorNet)"
            ),
            distribution_note=(
                "version-pinned dataset name; the platform serves no Last-Modified/ETag, "
                "so the vintage is the sha256 of the downloaded GeoTIFF"
            ),
            base_url=DOWNLOAD_URL,
            statistic=f"n/a — categorical land use, single state year ({STATE_YEAR})",
            grid={
                "crs": "EPSG:31370",
                "resolution_m": RES_M,
                "bounding_policy": (
                    "full published raster: the target-grid extent padded "
                    f"{PAD_M:g} m, clamped to the published extent (the source "
                    "publishes less than the padded window on the west, east and "
                    "south); no polygon mask at fetch time"
                ),
            },
            value_encoding={
                "values": "int32 class codes as published, undecoded",
                "nodata": NODATA,
                "legend_check": "transcribed legend verified against the live WMS GetStyles SLD",
                "classes": {
                    str(code): {"label": label, "color": color}
                    for code, (label, color) in sorted(CLASSES.items())
                },
            },
            decode_factors={},
        ),
    )


# ---------------------------------------------------------------------------
# Aligned Source: Linda-derived Predictors on the Bandstack grid
# ---------------------------------------------------------------------------


def sealed_water_mask(
    frac_sealed: np.ndarray, frac_water: np.ndarray, *, threshold: float = 0.9
) -> np.ndarray:
    """True where a cell is dominated by sealed + water land use (share >=
    ``threshold``) and is therefore removed from the modelling domain.

    A pure function of the aligned fraction bands: changing the threshold
    re-applies the rule, never re-fetches or re-derives anything. The
    default is an explicit Catalog decision (data/README.md), to be
    re-evaluated once the DNA sample inventory arrives. Cells without
    fractions (NaN) stay False — they are already outside the domain via
    the all-finite rule.

    The comparison carries a 1e-6 tolerance so ``>=`` means mathematical
    ``>=`` despite float representation: fractions step by 1/400 (0.0025),
    so the tolerance never moves a decision except at an exactly-at-
    threshold share (e.g. a 360/400 parking cell), which the rule means to
    remove.
    """
    return (frac_sealed + frac_water) >= threshold - 1e-6


def majority_class(
    grid: GridSpec,
    *,
    master: GridSpec | None = None,
    raw_dir: Path | None = None,
) -> np.ndarray:
    """The most abundant legend class per cell (float32 class codes, NaN
    where nothing is classified and outside the Study Area).

    A stratification/visualization aid for the notebook, deliberately not
    an aligned band: no share threshold — even a small plurality wins — and
    ties go to the lower class code.
    """
    master = from_preset("lambert72", res=10) if master is None else master
    raw_dir = raw_dir if raw_dir is not None else RAW_DIR
    f = grid.aggregation_factor(master)
    arr = _load_master(master, raw_dir)
    counts = np.zeros((len(CLASSES), *grid.shape), dtype=np.int16)
    for code in sorted(CLASSES):
        counts[code - 1] = (arr == code).reshape(grid.height, f, grid.width, f).sum(axis=(1, 3))
    classified = counts.sum(axis=0)
    band = np.where(classified > 0, counts.argmax(axis=0) + 1, 0).astype(np.float32)
    band[classified == 0] = np.nan
    band[~grid.mask()] = np.nan
    return band


def _load_master(master: GridSpec, raw_dir: Path) -> np.ndarray:
    """The raw class codes on the master grid (int32, NODATA outside the
    published coverage).

    The master grid exceeds the published raster on the west, east and
    south margins; the raw store must sit exactly on the master lattice so
    that loading is a pure clip — an origin off the 10 m lattice is a
    misregistration and fails loudly instead of silently resampling.
    """
    with rasterio.open(raw_dir / f"{LAYER}.tif") as ds:
        if ds.crs != LAMBERT72 or ds.res != (RES_M, RES_M):
            raise RuntimeError(f"{LAYER}: raw store is not on the native Lambert 72 10 m grid")
        col0 = (ds.transform.c - master.transform.c) / RES_M
        row0 = (master.transform.f - ds.transform.f) / RES_M
        if col0 % 1 or row0 % 1:
            raise RuntimeError(f"{LAYER}: raw store origin is off the master lattice")
        col0, row0 = int(col0), int(row0)
        escapes = (
            col0 < 0
            or row0 < 0
            or col0 + ds.width > master.width
            or row0 + ds.height > master.height
        )
        if escapes:
            raise RuntimeError(f"{LAYER}: raw store does not sit inside the master grid")
        arr = np.full(master.shape, NODATA, dtype="int32")
        arr[row0 : row0 + ds.height, col0 : col0 + ds.width] = ds.read(1)
    unknown = set(np.unique(arr).tolist()) - {NODATA} - set(CLASSES)
    if unknown:
        raise RuntimeError(f"{LAYER}: unexpected class codes {sorted(unknown)}")
    return arr


def _group_counts(grid: GridSpec, master: GridSpec, arr: np.ndarray) -> np.ndarray:
    """Subcell counts per fraction group per target cell: shape
    (n_groups + 1, *grid.shape); the UNGROUPED row counts unclassified
    subcells."""
    f = grid.aggregation_factor(master)
    grouped = np.full(arr.shape, UNGROUPED, dtype=np.uint8)
    valid = (arr >= 1) & (arr <= max(CLASSES))
    grouped[valid] = _LUT[arr[valid]]
    counts = np.zeros((UNGROUPED + 1, *grid.shape), dtype=np.int32)
    block = grouped.reshape(grid.height, f, grid.width, f)
    for g in range(UNGROUPED + 1):
        counts[g] = (block == g).sum(axis=(1, 3))
    return counts


def _fractions(counts: np.ndarray, f: int) -> np.ndarray:
    """Renormalized group fractions (n_groups, H, W): count / classified, so
    the bands sum to 1 exactly wherever they are finite; NaN where the
    classified share of the cell is under CLASSIFIED_FLOOR."""
    classified = counts[:UNGROUPED].sum(axis=0)
    floor = classified >= f * f * CLASSIFIED_FLOOR
    frac = counts[:UNGROUPED].astype(np.float64) / np.maximum(classified, 1)
    frac[:, ~floor] = np.nan
    return frac


def _distance_band(
    grid: GridSpec, master: GridSpec, arr: np.ndarray, codes: tuple[int, ...]
) -> np.ndarray:
    """One distance band: the Euclidean distance transform of the target
    group on the 10 m master grid (metres), block-meaned onto ``grid`` — the
    expected distance to the nearest target cell for a random point inside
    each cell."""
    f = grid.aggregation_factor(master)
    presence = np.zeros(arr.shape, dtype=bool)
    for code in codes:
        presence |= arr == code
    dist = ndi.distance_transform_edt(~presence)
    dist *= RES_M
    return dist.reshape(grid.height, f, grid.width, f).mean(axis=(1, 3))


def _context_band(frac_src: np.ndarray, half: int) -> np.ndarray:
    """One context band: the boxcar mean (2*half+1 cells) of a fraction band,
    renormalized over cells that carry fractions — habitat amount in the
    surrounding landscape, in [0, 1]."""
    valid = np.isfinite(frac_src)
    size = 2 * half + 1
    num = ndi.uniform_filter(np.where(valid, frac_src, 0.0), size=size, mode="constant")
    den = ndi.uniform_filter(valid.astype(np.float64), size=size, mode="constant")
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def _shannon(frac: np.ndarray) -> np.ndarray:
    """Shannon heterogeneity over the 9 terrestrial group shares
    (renormalized; water excluded): -sum p ln p, NaN where the cell has no
    fractions or no terrestrial share at all."""
    ter = np.array([i for i in range(UNGROUPED) if i != _WATER])
    shares = frac[ter]
    tot = shares.sum(axis=0)
    p = np.divide(shares, tot, out=np.full_like(shares, np.nan), where=tot > 0)
    return -xlogy(p, p).sum(axis=0)


def _unit(name: str) -> str:
    """The unit recorded per band in the Provenance Record."""
    if name.startswith("dist_"):
        return "m"
    if name == SHANNON_BAND:
        return "-"
    return "0-1"


def align(
    grid: GridSpec,
    *,
    master: GridSpec | None = None,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
) -> tuple[Path, list[dict]]:
    """Derive every Linda band onto ``grid`` into one multiband float32 GeoTIFF.

    Linda is never warped (categorical): the raw store sits on the master
    grid's lattice, so the fold onto ``grid`` is an exact integer
    aggregation. Fractions are renormalized subcell counts, NaN under the
    classified floor; distances are block means of the 10 m distance
    transform in metres; context bands are boxcar means of the unmasked
    fractions; the Study Area mask is applied on write. Returns the output
    path and per-band statistics for verification.
    """
    master = from_preset("lambert72", res=10) if master is None else master
    raw_dir = raw_dir if raw_dir is not None else RAW_DIR
    out_dir = out_dir if out_dir is not None else ALIGNED_DIR
    f = grid.aggregation_factor(master)
    arr = _load_master(master, raw_dir)
    counts = _group_counts(grid, master, arr)
    frac = _fractions(counts, f)

    bands: list[tuple[str, np.ndarray]] = list(zip(FRACTION_GROUPS, frac, strict=True))
    for name, codes in DISTANCE_GROUPS.items():
        bands.append((name, _distance_band(grid, master, arr, codes)))
    for name, src, half in CONTEXT_BANDS:
        bands.append((name, _context_band(frac[list(FRACTION_GROUPS).index(src)], half)))
    bands.append((SHANNON_BAND, _shannon(frac)))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ALIGNED_NAME
    mask = grid.mask()
    stats: list[dict] = []
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=len(BANDS),
        dtype="float32",
        crs=grid.crs,
        transform=grid.transform,
        nodata=np.nan,
        compress="deflate",
        predictor=3,
        bigtiff="if_safer",
    ) as dst:
        for i, (name, band) in enumerate(bands, start=1):
            out = np.array(band, dtype=np.float32)
            out[~mask] = np.nan
            dst.write(out, i)
            dst.set_band_description(i, name)
            valid = out[mask & np.isfinite(out)]
            stats.append(
                {
                    "layer": name,
                    "unit": _unit(name),
                    "valid_inside": int(valid.size),
                    "nan_inside_frac": float(1.0 - valid.size / mask.sum()),
                    "min": float(valid.min()) if valid.size else None,
                    "max": float(valid.max()) if valid.size else None,
                }
            )
    print(f"aligned stack written: {out_path} ({len(BANDS)} bands)")
    return out_path, stats


def _recount_cell(
    src: rasterio.DatasetReader, grid: GridSpec, r: int, c: int
) -> tuple[np.ndarray, int]:
    """Recount one cell's fraction groups straight from the raw raster: a
    window read with its own bounds math, independent of the fold path — a
    misregistered fold cannot reproduce it."""
    res = grid.res
    x0, x1 = grid.transform.c + c * res, grid.transform.c + (c + 1) * res
    y1, y0 = grid.transform.f - r * res, grid.transform.f - (r + 1) * res
    win = window_outward(src.transform, (x0, y0, x1, y1))
    sub = src.read(1, window=win)
    counts = np.array([np.isin(sub, codes).sum() for codes in FRACTION_GROUPS.values()])
    return counts, int((sub != NODATA).sum())


def verify_aligned(
    path: Path,
    grid: GridSpec,
    *,
    master: GridSpec | None = None,
    raw_dir: Path | None = None,
    anchors: dict[str, tuple[float, float]] | None = None,
) -> list[dict]:
    """Run the post-align checks; returns a list of {name, ok, detail}.

    The independent paths: the fraction spot check recounts raw subcells
    through rasterio windows with their own bounds math, and the distance
    structure check asks the raw store for fully-target cells and demands
    zero distance there. The distance and context math itself is pinned by
    unit tests on synthetic grids.
    """
    master = from_preset("lambert72", res=10) if master is None else master
    raw_dir = raw_dir if raw_dir is not None else RAW_DIR
    f = grid.aggregation_factor(master)
    checks: list[dict] = []

    with rasterio.open(path) as ds:
        fingerprint_ok = (
            ds.crs == grid.crs
            and ds.transform == grid.transform
            and ds.width == grid.width
            and ds.height == grid.height
            and list(ds.descriptions) == BANDS
        )
        idx = {d: i + 1 for i, d in enumerate(ds.descriptions)}
    checks.append(
        {
            "name": "grid fingerprint",
            "ok": bool(fingerprint_ok),
            "detail": "CRS/transform/shape/band names",
        }
    )

    mask = grid.mask()
    with rasterio.open(path) as ds:
        frac = np.stack([ds.read(idx[name]) for name in FRACTION_GROUPS])
        dist = {name: ds.read(idx[name]) for name in DISTANCE_GROUPS}

    finite = np.isfinite(frac).all(axis=0)
    worst = float(np.abs(frac.sum(axis=0)[finite] - 1.0).max()) if finite.any() else 0.0
    checks.append(
        {
            "name": "fractions sum to 1",
            "ok": worst <= 1e-5,
            "detail": (
                f"max |sum - 1| = {worst:.2e} over {int((mask & finite).sum())} cells with "
                f"fractions; {int((mask & ~finite).sum())} masked cells under the "
                f"{CLASSIFIED_FLOOR:.0%} classified floor"
            ),
        }
    )

    anchor_map = CITIES if anchors is None else anchors
    lons = [lon for lon, _ in anchor_map.values()]
    lats = [lat for _, lat in anchor_map.values()]
    xs, ys = transform("EPSG:4326", grid.crs, lons, lats)
    rows, cols = rasterio.transform.rowcol(grid.transform, list(xs), list(ys))
    lines: list[str] = []
    spot_ok = True
    with rasterio.open(raw_dir / f"{LAYER}.tif") as src:
        for (name, _), r, c in zip(anchor_map.items(), rows, cols, strict=True):
            if not (0 <= r < grid.height and 0 <= c < grid.width):
                lines.append(f"{name}: outside this grid, skipped")
                continue
            counts, classified = _recount_cell(src, grid, r, c)
            if classified >= f * f * CLASSIFIED_FLOOR:
                diff = float(np.abs(frac[:, r, c] - counts / classified).max())
                spot_ok &= diff <= 1e-6
                lines.append(
                    f"{name}: worst |aligned - recount| = {diff:.2e} "
                    f"({classified}/{f * f} classified)"
                )
            else:
                spot_ok &= not np.isfinite(frac[:, r, c]).any()
                lines.append(f"{name}: {classified}/{f * f} classified, fractions NaN as expected")
    checks.append(
        {"name": "fraction spot recount", "ok": bool(spot_ok), "detail": "; ".join(lines)}
    )

    arr = _load_master(master, raw_dir)
    dist_lines: list[str] = []
    dist_ok = True
    for name, codes in DISTANCE_GROUPS.items():
        presence = np.zeros(arr.shape, dtype=bool)
        for code in codes:
            presence |= arr == code
        pure = presence.reshape(grid.height, f, grid.width, f).all(axis=(1, 3)) & mask
        d = dist[name][mask]
        n = int(pure.sum())
        worst_pure = float(dist[name][pure].max()) if n else 0.0
        dist_ok &= bool(np.isfinite(d).all()) and bool((d >= 0).all()) and worst_pure == 0.0
        dist_lines.append(
            f"{name}: {n} pure cells (max dist there {worst_pure:.1f} m), "
            f"range [{d.min():.0f}, {d.max():.0f}] m"
        )
    checks.append(
        {"name": "distance structure", "ok": bool(dist_ok), "detail": "; ".join(dist_lines)}
    )

    with rasterio.open(path) as ds:
        ctx = {name: ds.read(idx[name]) for name, _, _ in CONTEXT_BANDS}
        shannon = ds.read(idx[SHANNON_BAND])
    ctx_ok = True
    ctx_lines: list[str] = []
    for name, band in ctx.items():
        v = band[mask & np.isfinite(band)]
        lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 0.0)
        ctx_ok &= bool(-1e-6 <= lo <= hi <= 1.0 + 1e-6)
        ctx_lines.append(f"{name}: [{lo:.3f}, {hi:.3f}]")
    checks.append({"name": "context range", "ok": bool(ctx_ok), "detail": "; ".join(ctx_lines)})

    sv = shannon[mask & np.isfinite(shannon)]
    if sv.size:
        shannon_ok = bool(sv.min() >= -1e-6) and bool(sv.max() <= float(np.log(9)) + 1e-6)
        detail = f"[{float(sv.min()):.3f}, {float(sv.max()):.3f}] over {sv.size} cells (bound ln 9)"
    else:
        shannon_ok = False
        detail = "no finite cells"
    checks.append({"name": "shannon range", "ok": shannon_ok, "detail": detail})

    removed = sealed_water_mask(frac[_SEALED], frac[_WATER])
    n_removed = int((removed & mask).sum())
    checks.append(
        {
            "name": "sealed+water domain mask (report)",
            "ok": True,
            "detail": (
                f"threshold 0.9 removes {n_removed} cells ({n_removed / mask.sum():.2%} of the "
                "Study Area) — informational; the threshold is a Catalog decision, "
                "re-evaluated once the sample inventory arrives"
            ),
        }
    )
    return checks


def _grid_fingerprint(grid: GridSpec) -> dict:
    """The target grid as recorded in the Aligned Source Provenance Record."""
    return {
        "crs": grid.crs.to_string(),
        "transform": [
            grid.transform.a,
            grid.transform.b,
            grid.transform.c,
            grid.transform.d,
            grid.transform.e,
            grid.transform.f,
        ],
        "width": grid.width,
        "height": grid.height,
    }


def _raw_vintage(raw_dir: Path) -> str | None:
    """The sha256 vintage recorded by the last verified raw fetch."""
    try:
        with open(raw_dir / "_metadata.json") as f:
            return json.load(f)["distribution"]["file_last_modified"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def ensure_aligned(
    grid: GridSpec,
    *,
    master: GridSpec | None = None,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    anchors: dict[str, tuple[float, float]] | None = None,
) -> list[dict]:
    """Align, verify, and record the Linda Aligned Source in one call.

    Derives the 22 Predictor bands from the raw store (``align``), prints
    the per-band summary, runs the post-align checks (``verify_aligned``),
    and writes the Provenance Record sidecar beside the stack — the Record
    is owned by the code that aligns. ``anchors`` overrides the recount
    spot locations (lon/lat). Returns the checks; the caller decides what
    to do with failures.
    """
    path, stats = align(grid, master=master, raw_dir=raw_dir, out_dir=out_dir)

    print("\nper-band summary (inside Study Area mask):")
    for s in stats:
        lo = "-" if s["min"] is None else f"{s['min']:8.2f}"
        hi = "-" if s["max"] is None else f"{s['max']:8.2f}"
        print(f"  {s['layer']:18s} valid {1 - s['nan_inside_frac']:6.1%} [{lo}, {hi}] {s['unit']}")

    checks = verify_aligned(path, grid, master=master, raw_dir=raw_dir, anchors=anchors)
    master_g = from_preset("lambert72", res=10) if master is None else master
    raw_dir_g = raw_dir if raw_dir is not None else RAW_DIR

    sidecar = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "grid": _grid_fingerprint(grid),
        "master_grid": {
            **_grid_fingerprint(master_g),
            "aggregation_factor": grid.aggregation_factor(master_g),
        },
        "source": (
            f"Landgebruik Vlaanderen toestand {STATE_YEAR} v3 (Departement Omgeving, "
            f"MercatorNet) via data/raw/linda; raw sha256 {_raw_vintage(raw_dir_g)}"
        ),
        "derivation": (
            "no warp — the raw store sits on the master grid's lattice, so the fold is an "
            "exact integer aggregation; fractions = per-group 10 m subcell counts "
            "renormalized over classified subcells (cells under 50% classified are NaN); "
            "distances = Euclidean distance transform on the 10 m master grid, block means, "
            "metres; context = boxcar mean of the 200 m fractions (11x11 for 1 km, 21x21 "
            "for 2 km), renormalized over cells with fractions; shannon = -sum p ln p over "
            "the 9 terrestrial group shares"
        ),
        "resampling": "none — Linda is never resampled",
        "encoding": "float32, NaN nodata",
        "mask": (
            "Study Area (GISCO NUTS 2021 BE2), all_touched=True, applied at align; "
            "distance targets and context windows use every cell Linda covers"
        ),
        "domain_mask": {
            "rule": "frac_sealed + frac_water >= threshold -> out of the modelling domain",
            "threshold": 0.9,
            "note": (
                "explicit Catalog decision (data/README.md); not persisted — apply "
                "bandstack.sources.linda.sealed_water_mask to the fraction bands; "
                "re-evaluate once the DNA sample inventory arrives"
            ),
        },
        "bands": stats,
        "verification": checks,
    }
    sidecar_path = path.parent / "_metadata.json"
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"\nsidecar written: {sidecar_path}")
    return checks
