"""Build orchestration: ensure raw stores, align sources, verify, record."""

from __future__ import annotations

from bandstack.grid import from_preset
from bandstack.sources import linda, soilgrids


def main(*, force: bool = False) -> None:
    grid = from_preset("lambert72")
    master = from_preset("lambert72", res=10)
    print(
        f"target grid: {grid.crs.to_string()}, {grid.res:g} m cells, "
        f"{grid.width}×{grid.height} = {grid.width * grid.height:,} cells"
    )
    print(
        f"master grid: {master.crs.to_string()}, {master.res:g} m cells, "
        f"{master.width}×{master.height} = {master.width * master.height:,} cells"
    )

    soilgrids.fetch_raw(grid, force=force)
    linda.fetch_raw(master, force=force)

    sources = [
        ("soilgrids", soilgrids.ensure_aligned(grid)),
        ("linda", linda.ensure_aligned(grid, master=master)),
    ]

    print("\nverification:")
    failed = False
    for source, checks in sources:
        for c in checks:
            failed |= not c["ok"]
            print(f"  [{source}] [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")

    if failed:
        raise SystemExit("verification FAILED")
    print("all checks passed")
