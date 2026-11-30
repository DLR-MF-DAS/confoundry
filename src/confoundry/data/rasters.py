"""Raster output with the original reference grid preserved."""

from pathlib import Path
import numpy as np
import rasterio


def save_geotiff(
    array,
    reference_geotiff,
    output_path,
    nodata=None,
    compress="deflate",
    overwrite=True,
):
    """
    Save a NumPy array as a GeoTIFF using the spatial metadata and profile
    from a reference GeoTIFF.

    The input array must have the same spatial dimensions as the reference.
    A 2D array is written as a single-band GeoTIFF, while a 3D array is
    interpreted as (bands, height, width).

    Parameters
    ----------
    array : np.ndarray
        Data to write (H, W) or (bands, H, W).
    reference_geotiff : str or Path
        Path to an existing GeoTIFF whose profile (CRS, transform, etc.)
        will be reused.
    output_path : str or Path
        Path where the output GeoTIFF will be written.
    nodata : optional
        Nodata value to set in the output file. If None, the reference
        nodata value is kept.
    compress : str or None
        GeoTIFF compression method (e.g. "deflate", "lzw").
    overwrite : bool
        Whether to overwrite an existing output file.

    Returns
    -------
    None
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(output_path)
    if array.ndim == 2:
        data = array[np.newaxis, ...]
    elif array.ndim == 3:
        data = array
    else:
        raise ValueError("array must be 2D or 3D")
    with rasterio.open(reference_geotiff) as ref:
        if data.shape[1] != ref.height or data.shape[2] != ref.width:
            raise ValueError("array shape does not match reference geotiff")
        profile = ref.profile.copy()
    profile.update(
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
    )
    if compress:
        profile["compress"] = compress
    if nodata is not None:
        profile["nodata"] = nodata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data)
