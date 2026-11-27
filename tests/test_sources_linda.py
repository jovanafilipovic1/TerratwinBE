"""Tests for the Linda Source adapter (no network)."""

import json
import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform

from bandstack.grid import GridSpec, from_preset
from bandstack.sources import linda

# The publisher's SLD for lu_landgebruik_vlaa_2025_v3, fetched live
# 2026-11-19 (identical to the copy inside the distribution zip). The
# transcription in linda.CLASSES must reproduce it exactly.
_PUBLISHED_SLD = """<?xml version="1.0" encoding="UTF-8"?>
<StyledLayerDescriptor xmlns="http://www.opengis.net/sld" xmlns:sld="http://www.opengis.net/sld"
  xmlns:ogc="http://www.opengis.net/ogc" xmlns:gml="http://www.opengis.net/gml" version="1.0.0">
  <UserLayer>
    <sld:UserStyle>
      <sld:Name>lu_landgebruik_vlaa_2025_v3</sld:Name>
      <sld:FeatureTypeStyle>
        <sld:Rule>
          <sld:RasterSymbolizer>
            <sld:ColorMap type="values">
              <sld:ColorMapEntry color="#ff0000" quantity="1" label="Huizen en tuinen"/>
              <sld:ColorMapEntry color="#8400a8" quantity="2" label="Industrie"/>
              <sld:ColorMapEntry color="#ff00c5" quantity="3" label="Commerciële doeleinden"/>
              <sld:ColorMapEntry color="#002673" quantity="4" label="Diensten"/>
              <sld:ColorMapEntry color="#686868" quantity="5" label="Transportinfrastructuur"/>
              <sld:ColorMapEntry color="#ffaa00" quantity="6" label="Recreatie"/>
              <sld:ColorMapEntry color="#a87000" quantity="7"
                label="Landbouwgebouwen en -infrastructuur"/>
              <sld:ColorMapEntry color="#cccccc" quantity="8" label="Overige bebouwde terreinen"/>
              <sld:ColorMapEntry color="#828282" quantity="9" label="Overige onbebouwde terreinen"/>
              <sld:ColorMapEntry color="#dfe6a9" quantity="10" label="Actieve groeves"/>
              <sld:ColorMapEntry color="#df73ff" quantity="11" label="Luchthavens"/>
              <sld:ColorMapEntry color="#267300" quantity="12" label="Bos"/>
              <sld:ColorMapEntry color="#ffffbe" quantity="13" label="Akker"/>
              <sld:ColorMapEntry color="#a3ff73" quantity="14" label="Grasland in landbouwgebruik"/>
              <sld:ColorMapEntry color="#897044" quantity="15" label="Struikgewas"/>
              <sld:ColorMapEntry color="#ffd37f" quantity="16" label="Braakliggend en duinen"/>
              <sld:ColorMapEntry color="#005ce6" quantity="17" label="Water"/>
              <sld:ColorMapEntry color="#00a884" quantity="18" label="Moeras"/>
              <sld:ColorMapEntry color="#82ca5b" quantity="19" label="Overige graslanden"/>
            </sld:ColorMap>
          </sld:RasterSymbolizer>
        </sld:Rule>
      </sld:FeatureTypeStyle>
    </sld:UserStyle>
  </UserLayer>
</StyledLayerDescriptor>
"""


def test_transcribed_legend_matches_the_published_sld():
    """CLASSES is a faithful transcription of the publisher's SLD (labels and
    colors): a typo'd label or color would mislabel or miscolor every
    downstream product, and the fetch-time live-SLD check would fail."""
    assert linda.parse_sld(_PUBLISHED_SLD) == linda.CLASSES


def test_legend_is_19_contiguous_classes():
    """19 classes with contiguous codes 1–19 and #rrggbb colors — the codes
    are the raster's raw values, so gaps or extras mean a broken legend."""
    assert sorted(linda.CLASSES) == list(range(1, 20))
    for label, color in linda.CLASSES.values():
        assert label
        assert color.startswith("#") and len(color) == 7


def test_required_bounds_is_the_full_published_raster_for_our_grid():
    """The padded master-grid window strictly contains the published 2025
    extent, so the clamped window must equal the published raster exactly —
    the raw store keeps every published pixel and demands no more."""
    grid = from_preset("lambert72", res=10)
    assert linda.required_bounds(grid) == linda.PUBLISHED_BOUNDS


def test_required_bounds_clamps_each_side_independently():
    """A small grid whose padded extent pokes past the published edge on one
    side is clamped only there and padded normally on the other sides."""
    small = GridSpec(
        crs=linda.LAMBERT72,
        transform=Affine(10.0, 0.0, 255000.0, 0.0, -10.0, 244000.0),
        width=200,
        height=100,
    )  # x 255000–257000, y 243000–244000 — well inside
    w, s, e, n = linda.required_bounds(small)
    assert (w, s) == (255000.0 - 500.0, 243000.0 - 500.0)  # padded, not clamped
    assert e == 257000.0 + 500.0  # clamped at the published east edge


def _synthetic_published_raster(path, bounds, values):
    """A small Linda-shaped published raster: 10 m Lambert 72, int32, nodata
    −9999, values cycling through the given class codes."""
    w, s, e, n = bounds
    width, height = int((e - w) / 10), int((n - s) / 10)
    rng = np.random.default_rng(1)
    arr = rng.choice(values, size=(height, width)).astype("int32")
    profile = dict(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int32",
        crs=linda.LAMBERT72,
        transform=Affine(10.0, 0.0, w, 0.0, -10.0, n),
        nodata=linda.NODATA,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
    return arr


@pytest.fixture
def fake_published(monkeypatch, tmp_path):
    """A fake whole-file download (small raster placed near Leuven, inside
    the Study Area) plus a stubbed legend check — everything else in
    fetch_raw runs for real, network aside."""
    bounds = (174000.0, 173000.0, 174600.0, 173500.0)  # 60 x 50 cells
    raster = tmp_path / "published.tiff"
    expected = _synthetic_published_raster(raster, bounds, values=[1, 12, 13, 14, 17])
    monkeypatch.setattr(linda, "_cached_download", lambda: (raster, "0" * 64))
    monkeypatch.setattr(linda, "verify_legend", lambda: None)
    return bounds, raster, expected


def test_fetch_raw_end_to_end_from_a_fake_download(fake_published, tmp_path):
    """fetch_raw runs the whole raw-store process — window read, class-code
    assert, fetch gate, fractions, Provenance Record — against a synthetic
    published raster: the store must reproduce it exactly."""
    bounds, raster, expected = fake_published
    grid = from_preset("lambert72", res=10)
    raw_dir = tmp_path / "raw"

    written = linda.fetch_raw(grid, raw_dir=raw_dir, published_bounds=bounds)

    assert written == [linda.LAYER]
    out = raw_dir / f"{linda.LAYER}.tif"
    with rasterio.open(out) as ds:
        assert ds.crs == linda.LAMBERT72
        assert ds.nodata == linda.NODATA
        stored = ds.read(1)
        assert tuple(round(v, 6) for v in ds.bounds) == bounds
    assert np.array_equal(stored, expected)

    record = json.loads((raw_dir / "_metadata.json").read_text())
    assert record["layer_inventory"] == [linda.LAYER]
    assert record["distribution"]["file_last_modified"] == "0" * 64  # the sha vintage
    assert record["value_encoding"]["classes"]["13"] == {"label": "Akker", "color": "#ffffbe"}
    assert record["decode_factors"] == {}
    layers = record["layers"]
    assert layers[0]["name"] == linda.LAYER
    assert 0.0 < layers[0]["valid_frac_inside"] <= 1.0


def test_fetch_raw_is_idempotent(fake_published, tmp_path):
    """A second run keeps the stored file (nothing rewritten) and re-runs the
    gate against the same download; the recorded per-layer fetched_at
    survives from the first run."""
    bounds, _, _ = fake_published
    grid = from_preset("lambert72", res=10)
    raw_dir = tmp_path / "raw"

    linda.fetch_raw(grid, raw_dir=raw_dir, published_bounds=bounds)
    first_at = json.loads((raw_dir / "_metadata.json").read_text())["layers"][0]["fetched_at"]

    written = linda.fetch_raw(grid, raw_dir=raw_dir, published_bounds=bounds)
    assert written == []
    second = json.loads((raw_dir / "_metadata.json").read_text())["layers"]
    assert second[0]["fetched_at"] == first_at


def test_fetch_raw_rejects_unknown_class_codes(monkeypatch, tmp_path):
    """A value outside the legend (e.g. 20) fails the fetch loudly instead of
    silently storing an unlabeled class."""
    bounds = (174000.0, 173000.0, 174600.0, 173500.0)
    raster = tmp_path / "published.tiff"
    _synthetic_published_raster(raster, bounds, values=[1, 20])
    monkeypatch.setattr(linda, "_cached_download", lambda: (raster, "0" * 64))
    monkeypatch.setattr(linda, "verify_legend", lambda: None)

    with pytest.raises(RuntimeError, match="unexpected class codes"):
        linda.fetch_raw(
            from_preset("lambert72", res=10), raw_dir=tmp_path / "raw", published_bounds=bounds
        )


# ---------------------------------------------------------------------------
# Aligned Source: derivation, domain mask, majority
# ---------------------------------------------------------------------------

_SYNTH_ORIGIN = (174000.0, 173500.0)


def _synth_target_master(f: int = 4, cols: int = 15, rows: int = 10):
    """A (target, master) grid pair on one lattice near Leuven: target res
    f x 10 m, master 10 m, identical bounds — the aggregation factor is f."""
    res = f * 10.0
    target = GridSpec(
        crs=linda.LAMBERT72,
        transform=Affine(res, 0.0, _SYNTH_ORIGIN[0], 0.0, -res, _SYNTH_ORIGIN[1]),
        width=cols,
        height=rows,
    )
    master = GridSpec(
        crs=linda.LAMBERT72,
        transform=Affine(10.0, 0.0, _SYNTH_ORIGIN[0], 0.0, -10.0, _SYNTH_ORIGIN[1]),
        width=cols * f,
        height=rows * f,
    )
    return target, master


def _write_raw(path, arr, *, origin=_SYNTH_ORIGIN):
    """A Linda-shaped raw raster from a (H, W) class-code array (NODATA
    allowed) on the 10 m lattice at ``origin``."""
    profile = dict(
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="int32",
        crs=linda.LAMBERT72,
        transform=Affine(10.0, 0.0, origin[0], 0.0, -10.0, origin[1]),
        nodata=linda.NODATA,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype("int32"), 1)


def _pattern_codes():
    """A 60 x 40 master-grid code array with hand-designed cells (f = 4):
    (0,0) pure forest; (0,1) a 2:1:1 forest:crop:water mix; (0,2) exactly at
    the 50% floor; (0,3) below it; (1,0) all water; (1,1) sealed, water and
    forest; (2,0) a crop-forest tie; (3,3) nothing classified."""
    codes = np.full((40, 60), 13, dtype=np.int32)

    def fill(r, c, values):
        codes[r * 4 : r * 4 + 4, c * 4 : c * 4 + 4] = np.asarray(values).reshape(4, 4)

    fill(0, 0, [12] * 16)
    fill(0, 1, [12, 12, 13, 17] * 4)
    fill(0, 2, [linda.NODATA, linda.NODATA, 13, 13] * 4)
    fill(0, 3, [linda.NODATA, linda.NODATA, linda.NODATA, 13] * 4)
    fill(1, 0, [17] * 16)
    fill(1, 1, [1, 1, 17, 12] * 4)
    fill(2, 0, [13, 13, 12, 12] * 4)
    fill(3, 3, [linda.NODATA] * 16)
    return codes


@pytest.fixture
def aligned_synthetic(tmp_path):
    """The aligned artifact built from the hand-designed pattern (f = 4)."""
    target, master = _synth_target_master()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", _pattern_codes())
    path, stats = linda.align(target, master=master, raw_dir=raw_dir, out_dir=tmp_path / "aligned")
    return target, raw_dir, path, stats


def test_fraction_groups_partition_all_19_classes():
    """The ten fraction groups are a complete partition of the legend: every
    class belongs to exactly one group, so the bands sum to 1 wherever a
    cell has fractions at all."""
    codes = [c for group in linda.FRACTION_GROUPS.values() for c in group]
    assert sorted(codes) == list(range(1, 20))


def test_band_inventory_is_22_bands_in_canonical_order():
    """The aligned artifact carries 10 fractions + 7 distances + 4 context +
    Shannon, in exactly this order — band descriptions are the contract."""
    assert linda.BANDS == [
        "frac_forest",
        "frac_crop",
        "frac_agri_grass",
        "frac_shrub",
        "frac_bare_dune",
        "frac_marsh",
        "frac_other_grass",
        "frac_recreation",
        "frac_sealed",
        "frac_water",
        "dist_forest",
        "dist_water",
        "dist_marsh",
        "dist_transport",
        "dist_urban",
        "dist_industry",
        "dist_airport",
        "frac_forest_1km",
        "frac_forest_2km",
        "frac_sealed_1km",
        "frac_water_1km",
        "shannon",
    ]


def test_sealed_water_mask_applies_the_domain_rule():
    """True where sealed + water reaches the threshold (boundary inclusive
    — a 360/400 parking cell is removed); NaN cells stay False — they are
    already out of the domain via the all-finite rule — and the threshold
    is a pure argument, never a re-derive."""
    frac_sealed = np.array([0.70, 0.50, np.nan, 0.80, 0.30])
    frac_water = np.array([0.20, 0.35, 0.30, 0.15, 0.20])
    assert linda.sealed_water_mask(frac_sealed, frac_water).tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]
    assert linda.sealed_water_mask(frac_sealed, frac_water, threshold=0.5).tolist() == [
        True,
        True,
        False,
        True,
        True,  # 0.30 + 0.20 = 0.50: boundary inclusive at any threshold
    ]


def test_fractions_are_exact_renormalized_counts(aligned_synthetic):
    """Fractions are exact integer counts renormalized over classified
    subcells: pure forest is 1.0, the 2:1:1 mix is 0.5/0.25/0.25, the
    exactly-50%-classified cell stays finite, the 25% cell is NaN."""
    _, _, path, _ = aligned_synthetic
    with rasterio.open(path) as ds:
        idx = {d: i for i, d in enumerate(ds.descriptions)}
        forest = ds.read(idx["frac_forest"] + 1)
        crop = ds.read(idx["frac_crop"] + 1)
        water = ds.read(idx["frac_water"] + 1)
    assert (forest[0, 0], crop[0, 0], water[0, 0]) == (1.0, 0.0, 0.0)
    assert (forest[0, 1], crop[0, 1], water[0, 1]) == (0.5, 0.25, 0.25)
    assert crop[0, 2] == 1.0
    assert math.isnan(forest[0, 3]) and math.isnan(crop[0, 3])


def test_pure_target_cells_have_zero_distance(aligned_synthetic):
    """A cell entirely inside the target group has distance exactly zero —
    the polarity guard for the whole distance-transform chain."""
    _, _, path, _ = aligned_synthetic
    with rasterio.open(path) as ds:
        dist_forest = ds.read(ds.descriptions.index("dist_forest") + 1)
    assert dist_forest[0, 0] == 0.0


def test_distances_match_a_brute_force_field(tmp_path):
    """dist_forest equals the block mean of the exact Euclidean distances to
    the target cells — compared against a brute-force minimum over target
    coordinates, independent of scipy's transform."""
    target, master = _synth_target_master(f=2, cols=6, rows=6)
    codes = np.full((12, 12), 13, dtype=np.int32)
    codes[1, 2] = 12
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", codes)
    path, _ = linda.align(target, master=master, raw_dir=raw_dir, out_dir=tmp_path / "out")
    with rasterio.open(path) as ds:
        dist = ds.read(ds.descriptions.index("dist_forest") + 1)

    rr, cc = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    brute = np.sqrt((rr - 1) ** 2 + (cc - 2) ** 2) * 10.0
    expected = brute.reshape(6, 2, 6, 2).mean(axis=(1, 3))
    assert np.allclose(dist, expected, atol=1e-4)


def test_context_is_the_renormalized_boxcar(aligned_synthetic):
    """frac_forest_1km is the 11x11 boxcar mean of the forest fractions,
    renormalized over cells that carry fractions — recomputed here with
    plain padded sums as the reference."""
    target, _, path, _ = aligned_synthetic
    assert target.mask().all()  # interior grid: the file band is the unmasked input
    with rasterio.open(path) as ds:
        forest = ds.read(ds.descriptions.index("frac_forest") + 1)
        ctx = ds.read(ds.descriptions.index("frac_forest_1km") + 1)

    valid = np.isfinite(forest)
    filled = np.where(valid, forest, 0.0)
    pf = np.pad(filled, 5, mode="constant")
    pv = np.pad(valid, 5, mode="constant")
    num = np.zeros_like(filled)
    den = np.zeros_like(filled)
    for i in range(forest.shape[0]):
        for j in range(forest.shape[1]):
            num[i, j] = pf[i : i + 11, j : j + 11].sum()
            den[i, j] = pv[i : i + 11, j : j + 11].sum()
    expected = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    assert np.allclose(ctx, expected, atol=1e-6, equal_nan=True)


def test_shannon_over_terrestrial_groups(aligned_synthetic):
    """Shannon runs over the 9 terrestrial shares only: pure forest is 0,
    all-water has no terrestrial composition (NaN), and the sealed/water/
    forest cell gives the hand-computed 2/3 : 1/3 entropy."""
    _, _, path, _ = aligned_synthetic
    with rasterio.open(path) as ds:
        h = ds.read(ds.descriptions.index("shannon") + 1)
    assert h[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(h[1, 0])
    assert h[1, 1] == pytest.approx(
        -(2 / 3) * math.log(2 / 3) - (1 / 3) * math.log(1 / 3), abs=1e-5
    )


def test_majority_class_picks_plurality_with_lower_code_ties(tmp_path):
    """majority_class is the notebook visualization aid (not a band): most
    abundant class wins with no share threshold, ties go to the lower code,
    and cells with nothing classified are NaN."""
    target, master = _synth_target_master()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", _pattern_codes())
    band = linda.majority_class(target, master=master, raw_dir=raw_dir)
    assert band[0, 0] == 12
    assert band[2, 0] == 12  # 8 crop vs 8 forest: tie -> lower code
    assert band[0, 3] == 13  # 25% classified: plurality still wins
    assert math.isnan(band[3, 3])


def test_align_fails_loudly_on_off_lattice_raw(tmp_path):
    """A raw store whose origin is off the master lattice is a
    misregistration: the fold must fail loudly, never silently resample."""
    target, master = _synth_target_master()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", _pattern_codes(), origin=(174005.0, 173500.0))
    with pytest.raises(RuntimeError, match="off the master lattice"):
        linda.align(target, master=master, raw_dir=raw_dir, out_dir=tmp_path / "out")


def test_align_fails_loudly_when_raw_escapes_the_master_grid(tmp_path):
    """A raw store poking past the master extent (here: above its top edge)
    is not loadable by clip and must fail loudly."""
    target, master = _synth_target_master()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", _pattern_codes(), origin=(174000.0, 173600.0))
    with pytest.raises(RuntimeError, match="does not sit inside the master grid"):
        linda.align(target, master=master, raw_dir=raw_dir, out_dir=tmp_path / "out")


def test_ensure_aligned_writes_artifact_record_and_passing_checks(tmp_path):
    """The full ensure_aligned call on a synthetic raw store: a 22-band
    float32 artifact with the canonical band names, a sidecar Provenance
    Record (master grid, domain-mask rule, per-band stats, verification),
    and every check green — including the independent fraction recount at
    an in-grid anchor."""
    target, master = _synth_target_master()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_raw(raw_dir / f"{linda.LAYER}.tif", _pattern_codes())
    out_dir = tmp_path / "aligned"

    lon, lat = transform("EPSG:31370", "EPSG:4326", [174060.0], [173480.0])
    checks = linda.ensure_aligned(
        target,
        master=master,
        raw_dir=raw_dir,
        out_dir=out_dir,
        anchors={"anchor": (lon[0], lat[0])},
    )
    assert all(c["ok"] for c in checks)

    path = out_dir / linda.ALIGNED_NAME
    with rasterio.open(path) as ds:
        assert ds.count == 22
        assert list(ds.descriptions) == linda.BANDS
        assert ds.dtypes == ("float32",) * 22
    sidecar = json.loads((out_dir / "_metadata.json").read_text())
    assert sidecar["master_grid"]["aggregation_factor"] == 4
    assert len(sidecar["bands"]) == 22
    assert sidecar["domain_mask"]["threshold"] == 0.9
    assert len(sidecar["verification"]) == len(checks)
