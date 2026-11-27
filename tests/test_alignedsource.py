"""Tests for the generic Aligned Source process (bandstack.alignedsource)."""

import json

import numpy as np
import rasterio
from rasterio.transform import Affine

from bandstack import alignedsource
from bandstack.grid import LAMBERT72, GridSpec


def _inside_grid() -> GridSpec:
    """A small 40 m grid near Leuven, fully inside the Study Area (mask all
    True) — the artifact contract can be tested without border effects."""
    return GridSpec(
        crs=LAMBERT72,
        transform=Affine(40.0, 0.0, 174000.0, 0.0, -40.0, 173500.0),
        width=15,
        height=10,
    )


def test_write_stack_writes_the_artifact_contract(tmp_path):
    """One float32 band per (name, unit, array) entry: band descriptions =
    band names, NaN nodata, deflate; stats carry the layer/unit/valid/min/max
    schema. An empty band records null min/max instead of crashing."""
    grid = _inside_grid()
    assert grid.mask().all()  # precondition: interior grid
    gap = np.full(grid.shape, np.nan)
    gap[::2, :] = 0.5
    bands = [
        ("a_constant", "m", np.full(grid.shape, 3.0)),
        ("b_gap", "0-1", gap),
    ]
    path = tmp_path / "stack.tif"

    stats = alignedsource.write_stack(grid, bands, path)

    with rasterio.open(path) as ds:
        assert ds.count == 2
        assert ds.dtypes == ("float32",) * 2
        assert list(ds.descriptions) == ["a_constant", "b_gap"]
        assert ds.crs == grid.crs
        assert ds.transform == grid.transform
        a = ds.read(1)
    assert np.allclose(a, 3.0)
    assert [s["layer"] for s in stats] == ["a_constant", "b_gap"]
    assert stats[0]["unit"] == "m"
    assert (stats[0]["min"], stats[0]["max"]) == (3.0, 3.0)
    assert stats[1]["valid_inside"] == 5 * grid.width  # odd rows NaN


def test_fingerprint_check_detects_band_name_drift(tmp_path):
    """The fingerprint check passes on the stack as written and fails on
    drifted band names — CRS/transform/shape/names all compared."""
    grid = _inside_grid()
    path = tmp_path / "stack.tif"
    alignedsource.write_stack(grid, [("a", "-", np.ones(grid.shape))], path)

    assert alignedsource.fingerprint_check(path, grid, ["a"])["ok"]
    assert not alignedsource.fingerprint_check(path, grid, ["renamed"])["ok"]


def test_ensure_reports_empty_band_but_writes_everything(tmp_path):
    """A band with no valid cells inside the Study Area fails the
    module-owned band-validity check, yet the artifact, the null min/max
    stats, and the Provenance Record are still written — a report, not a
    crash. Module checks run first, the Source's checks after, and the
    record prose is merged verbatim."""
    grid = _inside_grid()
    out_path = tmp_path / "stack.tif"
    seen: dict = {}

    def derive():
        return [
            ("ok_band", "-", np.full(grid.shape, 1.0)),
            ("empty_band", "-", np.full(grid.shape, np.nan)),
        ]

    def checks(path, stats):
        seen["path"], seen["stats"] = path, stats
        return [{"name": "source check", "ok": True, "detail": "fine"}]

    all_checks = alignedsource.ensure(
        grid,
        out_path=out_path,
        derive=derive,
        checks=checks,
        record={"source": "Fake Source", "resampling": "none"},
    )

    assert [c["name"] for c in all_checks] == [
        "grid fingerprint",
        "band validity",
        "source check",
    ]
    assert all_checks[0]["ok"] is True
    assert all_checks[1]["ok"] is False
    assert "empty_band" in all_checks[1]["detail"]
    assert out_path.exists()  # artifact written despite the failing check
    assert seen["path"] == out_path
    assert seen["stats"][0]["layer"] == "ok_band"

    sidecar = json.loads((tmp_path / "_metadata.json").read_text())
    assert sidecar["source"] == "Fake Source"
    assert sidecar["bands"][1]["min"] is None and sidecar["bands"][1]["max"] is None
    assert sidecar["verification"] == all_checks
    assert sidecar["grid"]["width"] == grid.width
    with rasterio.open(out_path) as ds:
        assert list(ds.descriptions) == ["ok_band", "empty_band"]
