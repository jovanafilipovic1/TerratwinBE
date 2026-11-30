"""Shared test helpers: the synthetic-GeoTIFF primitive."""

import rasterio


def write_tif(path, arr, *, transform, crs, nodata=None):
    """Write arr to path as a one-band GeoTIFF: dtype follows the array."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype=arr.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)
