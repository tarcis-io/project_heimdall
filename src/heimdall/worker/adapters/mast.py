"""Discover and cache original products from MAST's public mission directories."""

import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

from heimdall.core import (
    FluxColumn,
    InvalidInput,
    Mission,
    RawObservation,
    RetryableError,
    Target,
)

from .fits import decode

_ROOT = "https://archive.stsci.edu/missions"


def _directory(target: Target, sector: int | None) -> tuple[str, str]:
    identifier = target.catalog_id
    if not re.fullmatch(r"[0-9]{1,16}", identifier) or int(identifier) == 0:
        raise InvalidInput("Expected a positive numeric catalog ID")
    if target.mission == Mission.TESS:
        if sector is None or not 1 <= sector <= 9999:
            raise InvalidInput("Specify a TESS sector")
        tic = identifier.zfill(16)
        path = "/".join(tic[i : i + 4] for i in range(0, 16, 4))
        return (
            f"{_ROOT}/tess/tid/s{sector:04d}/{path}/",
            rf"tess[0-9]{{13}}-s{sector:04d}-{tic}-[0-9]{{4}}-s_lc\.fits",
        )
    if sector is not None or len(identifier) > 9:
        raise InvalidInput("Kepler searches take only a KIC ID")
    kic = identifier.zfill(9)
    return (
        f"{_ROOT}/kepler/lightcurves/{kic[:4]}/{kic}/",
        rf"kplr{kic}-[0-9]{{13}}_llc\.fits",
    )


@dataclass(frozen=True, slots=True)
class Product:
    target: Target
    filename: str
    sector: int | None = None

    @property
    def url(self) -> str:
        directory, pattern = _directory(self.target, self.sector)
        if not re.fullmatch(pattern, self.filename):
            raise InvalidInput("Product filename does not match target")
        return directory + self.filename


def _get(url: str) -> bytes:
    try:
        with urlopen(url, timeout=60) as response:
            return bytes(response.read())
    except HTTPError as exc:
        if exc.code == 404 and url.endswith("/"):
            return b""
        if exc.code < 500 and exc.code not in {408, 429}:
            raise InvalidInput(f"MAST rejected {url} (HTTP {exc.code})") from exc
        raise RetryableError(f"MAST unavailable (HTTP {exc.code})") from exc
    except OSError as exc:
        raise RetryableError(f"Cannot retrieve {url}") from exc


def search_products(
    target: Target, *, sector: int | None = None
) -> tuple[Product, ...]:
    """List Kepler quarters or a specified TESS sector for a catalog ID."""
    directory, pattern = _directory(target, sector)
    names = re.findall(r'href="(' + pattern + r')"', _get(directory).decode())
    return tuple(Product(target, name, sector) for name in sorted(set(names)))


def fetch_product(
    product: Product,
    cache: Path,
    *,
    flux: FluxColumn = FluxColumn.PDCSAP,
    expected_sha256: str | None = None,
) -> RawObservation:
    """Validate the entire file before publishing it to the local cache."""
    url = product.url
    path = cache / product.filename
    cached = path.is_file()
    data = path.read_bytes() if cached else _get(url)
    observation = decode(data, url, flux)
    if (
        observation.target.mission != product.target.mission
        or int(observation.target.catalog_id) != int(product.target.catalog_id)
        or (
            product.sector is not None
            and observation.sector_or_quarter != product.sector
        )
    ):
        raise InvalidInput("Archive product metadata does not match request")
    if (
        expected_sha256 is not None
        and observation.provenance.revision != expected_sha256
    ):
        raise InvalidInput("Unexpected product revision")
    if not cached:
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / product.filename
            staged.write_bytes(data)
            staged.replace(path)
    return observation
