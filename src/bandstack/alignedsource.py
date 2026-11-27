"""The generic Aligned Source process: artifact writer, per-band
statistics, the shared verification checks, and the Provenance Record —
behind one call, for any Source.

A Source adapter supplies everything Source-specific: ``derive()`` — the
materialized band list ``[(name, unit, array)]`` on the target grid, by
whatever route the Source takes (one warp per layer for continuous
sources, the exact integer fold for categorical ones); ``checks(path,
stats)`` — the Source-specific verification checks; and ``record`` — the
prose embedded verbatim in the Aligned Source Provenance Record. This
module owns the process around them (the artifact contract of ADR-0006):

- the artifact: one multiband float32 GeoTIFF, band descriptions = band
  names, NaN nodata, Study Area mask applied at align, deflate;
- per-band statistics, with the empty-band guard: a band with no valid
  cells inside the mask records null min/max instead of crashing;
- the module-owned checks: the grid fingerprint (CRS/transform/shape/
  band names) and band validity — every band must have valid cells
  inside the Study Area, because one empty band would zero ADR-0001's
  all-finite modelling domain;
- the Record skeleton (created_at, grid, bands, verification) with the
  Source's prose merged verbatim, overwritten per run.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio

from bandstack.grid import GridSpec

Band = tuple[str, str, np.ndarray]


def write_stack(
    grid: GridSpec,
    bands: Sequence[Band],
    out_path: Path,
    *,
    mask: np.ndarray | None = None,
) -> list[dict]:
    """Write the Aligned Source artifact: one float32 band per (name, unit,
    array) entry, band descriptions = band names, NaN outside the Study
    Area and wherever the band is NaN. Returns the per-band statistics;
    a band with no valid cells inside the mask gets null min/max.
    """
    if mask is None:
        mask = grid.mask()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats: list[dict] = []
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=len(bands),
        dtype="float32",
        crs=grid.crs,
        transform=grid.transform,
        nodata=np.nan,
        compress="deflate",
        predictor=3,
        bigtiff="if_safer",
    ) as dst:
        for i, (name, unit, band) in enumerate(bands, start=1):
            out = np.array(band, dtype=np.float32)
            out[~mask] = np.nan
            dst.write(out, i)
            dst.set_band_description(i, name)
            valid = out[mask & np.isfinite(out)]
            stats.append(
                {
                    "layer": name,
                    "unit": unit,
                    "valid_inside": int(valid.size),
                    "nan_inside_frac": float(1.0 - valid.size / mask.sum()),
                    "min": float(valid.min()) if valid.size else None,
                    "max": float(valid.max()) if valid.size else None,
                }
            )
    print(f"aligned stack written: {out_path} ({len(bands)} bands)")
    return stats


def grid_fingerprint(grid: GridSpec) -> dict:
    """The target grid as recorded in the Provenance Record."""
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


def fingerprint_check(path: Path, grid: GridSpec, band_names: Sequence[str]) -> dict:
    """The stack must sit exactly on the target grid, with the expected
    band names in the expected order."""
    with rasterio.open(path) as ds:
        ok = (
            ds.crs == grid.crs
            and ds.transform == grid.transform
            and ds.width == grid.width
            and ds.height == grid.height
            and list(ds.descriptions) == list(band_names)
        )
    return {"name": "grid fingerprint", "ok": bool(ok), "detail": "CRS/transform/shape/band names"}


def band_validity_check(stats: Sequence[dict]) -> dict:
    """Every band must have valid cells inside the Study Area: one empty
    band would zero ADR-0001's all-finite modelling domain."""
    empty = [s["layer"] for s in stats if s["valid_inside"] == 0]
    return {
        "name": "band validity",
        "ok": not empty,
        "detail": (
            f"no valid cells inside the Study Area: {', '.join(empty)}"
            if empty
            else "every band has valid cells inside the Study Area"
        ),
    }


def print_summary(stats: Sequence[dict]) -> None:
    print("\nper-band summary (inside Study Area mask):")
    for s in stats:
        lo = "-" if s["min"] is None else f"{s['min']:8.2f}"
        hi = "-" if s["max"] is None else f"{s['max']:8.2f}"
        print(f"  {s['layer']:26s} valid {1 - s['nan_inside_frac']:6.1%} [{lo}, {hi}] {s['unit']}")


def ensure(
    grid: GridSpec,
    *,
    out_path: Path,
    derive: Callable[[], Sequence[Band]],
    checks: Callable[[Path, list[dict]], list[dict]],
    record: dict,
) -> list[dict]:
    """Ensure the Aligned Source at ``out_path`` and write its Provenance Record.

    The Source adapter supplies: ``derive()`` (the materialized band list
    ``(name, unit, array)`` on ``grid``), ``checks(path, stats)`` (the
    Source-specific verification checks), and ``record`` — the
    Source-specific prose merged verbatim into the sidecar. This module
    writes the artifact (``write_stack``), prints the per-band summary,
    runs the module-owned checks (grid fingerprint, band validity) plus
    the Source's, and writes the Provenance Record sidecar beside the
    stack — the Record is owned by the code that aligns. Returns the
    checks; the caller decides what to do with failures.
    """
    bands = derive()
    stats = write_stack(grid, bands, out_path)
    print_summary(stats)
    all_checks = [
        fingerprint_check(out_path, grid, [name for name, _, _ in bands]),
        band_validity_check(stats),
        *checks(out_path, stats),
    ]
    sidecar = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "grid": grid_fingerprint(grid),
        **record,
        "bands": stats,
        "verification": all_checks,
    }
    sidecar_path = out_path.parent / "_metadata.json"
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"\nsidecar written: {sidecar_path}")
    return all_checks
