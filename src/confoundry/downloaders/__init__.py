"Provider adapters and the shared downloader protocol.\n\nThese reusable provider classes support ERA5, SPEI, MODIS NDVI, ESA CCI land\ncover, and ECIRA. The configured production workflow ``confoundry.data.download``\nuses FetchEO; these classes remain available for direct integration and\nextension. Construction/downloads may require service credentials. The historic\nGMIA and WorldCover module files are placeholders; working ancillary-data\nutilities live in ``confoundry.data.covariates`` and ``confoundry.data.landcover``."

from confoundry._lazy import resolve

_EXPORTS = {
    "BaseDownloader": ("downloaders.downloader", "BaseDownloader"),
    "ItemDownloadReport": ("downloaders.downloader", "ItemDownloadReport"),
    "ERA5Downloader": ("downloaders.era5", "ERA5Downloader"),
    "SPEIDownloader": ("downloaders.spei", "SPEIDownloader"),
    "MODISNDVIDownloader": ("downloaders.modis_ndvi", "MODISNDVIDownloader"),
    "ESACCILandCoverDownloader": (
        "downloaders.esacci_landcover",
        "ESACCILandCoverDownloader",
    ),
    "ECIRADownloader": ("downloaders.ecira", "ECIRADownloader"),
}
__all__ = [
    "BaseDownloader",
    "ItemDownloadReport",
    "ERA5Downloader",
    "SPEIDownloader",
    "MODISNDVIDownloader",
    "ESACCILandCoverDownloader",
    "ECIRADownloader",
]


def __getattr__(name):
    return resolve(name, _EXPORTS)


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from confoundry.downloaders.downloader import BaseDownloader as BaseDownloader
    from confoundry.downloaders.downloader import (
        ItemDownloadReport as ItemDownloadReport,
    )
    from confoundry.downloaders.era5 import ERA5Downloader as ERA5Downloader
    from confoundry.downloaders.spei import SPEIDownloader as SPEIDownloader
    from confoundry.downloaders.modis_ndvi import (
        MODISNDVIDownloader as MODISNDVIDownloader,
    )
    from confoundry.downloaders.esacci_landcover import (
        ESACCILandCoverDownloader as ESACCILandCoverDownloader,
    )
    from confoundry.downloaders.ecira import ECIRADownloader as ECIRADownloader
