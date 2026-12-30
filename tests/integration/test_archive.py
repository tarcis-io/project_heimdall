"""Offline tests using small FITS files and recorded directory layouts."""

from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from astropy.io import fits  # type: ignore[import-untyped]

from heimdall.core import FluxColumn, InvalidInput, Mission, RetryableError, Target
from heimdall.engine import preprocess
from heimdall.worker import Product, fetch_product, read_fits, search_products

pytestmark = pytest.mark.integration
TIC = Target(Mission.TESS, "100100827")
KIC = Target(Mission.KEPLER, "10666592")
TESS = Product(TIC, "tess2018234235059-s0002-0000000100100827-0121-s_lc.fits", 2)
KEPLER = Product(KIC, "kplr010666592-2009259160929_llc.fits")


def fixture(
    *,
    tess: bool = True,
    unit: str = "e-/s",
    error_unit: str = "e-/s",
    errors: bool = True,
    system: str = "TDB",
    release: int = 25,
    sector: int = 2,
) -> bytes:
    primary = fits.PrimaryHDU()
    primary.header.update(
        TELESCOP="TESS" if tess else "Kepler",
        DATA_REL=release,
        PROCVER="spoc-5" if tess else "release/9.3",
        TICID=100100827,
        KEPLERID=10666592,
        SECTOR=sector,
        QUARTER=2,
    )
    cols = [
        fits.Column(name="TIME", format="D", array=[1.0, 2.0, 3.0]),
        fits.Column(
            name="PDCSAP_FLUX", format="E", array=[50.0, 60.0, 70.0], unit=unit
        ),
        fits.Column(name="SAP_FLUX", format="E", array=[100.0, 90.0, 80.0], unit=unit),
        fits.Column(
            name="QUALITY" if tess else "SAP_QUALITY", format="J", array=[0, 1, 0]
        ),
    ]
    if errors:
        cols.append(
            fits.Column(
                name="PDCSAP_FLUX_ERR",
                format="E",
                array=[1.0, 2.0, 3.0],
                unit=error_unit,
            )
        )
    table = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    table.header.update(
        TIMESYS=system,
        TIMEREF="SOLARSYSTEM",
        TIMEUNIT="d",
        BJDREFI=2457000 if tess else 2454833,
        BJDREFF=0.0,
        TIMEDEL=(120 if tess else 1765.46) / 86400,
        DEADC=0.8,
    )
    stream = BytesIO()
    fits.HDUList([primary, table]).writeto(stream, checksum=errors)
    return stream.getvalue()


@pytest.mark.parametrize("product", [TESS, KEPLER])
def test_discovery_and_cache(product: Product, tmp_path: Path) -> None:
    link = f'<a href="{product.filename}">file</a>'
    listing = (link + link + '<a href="other.fits">').encode()
    with patch(
        "heimdall.worker.adapters.mast.urlopen",
        side_effect=[BytesIO(listing), BytesIO(fixture(tess=product == TESS))],
    ) as get:
        assert search_products(product.target, sector=product.sector) == (product,)
        raw = fetch_product(product, tmp_path)
        assert get.call_count == 2
        assert get.call_args.args[0] == product.url
        assert (
            fetch_product(product, tmp_path, expected_sha256=raw.provenance.revision)
            == raw
        )
        assert raw.rows[0].time_bjd_tdb == (2457001 if product == TESS else 2454834)
        assert raw.rows[0].flux == 50
        assert raw.rows[0].error == 1
        assert raw.exposure_seconds == pytest.approx(0.8 * raw.cadence_seconds)
        assert preprocess(raw).retained == 2
        with pytest.raises(InvalidInput, match="revision"):
            fetch_product(product, tmp_path, expected_sha256="bad")


def test_local_sap(tmp_path: Path) -> None:
    path = tmp_path / "test.fits"
    path.write_bytes(fixture(errors=False))
    raw = read_fits(path, flux=FluxColumn.SAP)
    assert raw.rows[0].flux == 100
    assert raw.rows[0].error is None


def test_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "bad.fits"
    for data in (
        fixture(system="UTC"),
        fixture(tess=False, release=24),
        fixture(unit="ppm"),
        fixture(error_unit="ppm"),
        b"malformed",
        fixture()[:-1] + b"x",
    ):
        path.write_bytes(data)
        with pytest.raises(InvalidInput):
            read_fits(path)
    path.write_bytes(fixture()[:-100])
    with (
        pytest.warns(Warning, match="truncated"),
        pytest.raises(InvalidInput, match="Truncated"),
    ):
        read_fits(path)


def test_mismatch_is_not_cached(tmp_path: Path) -> None:
    with (
        patch(
            "heimdall.worker.adapters.mast.urlopen",
            return_value=BytesIO(fixture(sector=3)),
        ),
        pytest.raises(InvalidInput, match="metadata"),
    ):
        fetch_product(TESS, tmp_path)
    assert not list(tmp_path.iterdir())


def test_search_validation() -> None:
    for target, sector in [(Target(Mission.TESS, "../1"), 1), (TIC, None), (KIC, 2)]:
        with pytest.raises(InvalidInput):
            search_products(target, sector=sector)
    with pytest.raises(InvalidInput):
        _ = Product(KIC, "../bad").url
    with (
        patch("heimdall.worker.adapters.mast.urlopen", side_effect=TimeoutError),
        pytest.raises(RetryableError),
    ):
        search_products(KIC)


def test_missing_products_and_temporary_failures(tmp_path: Path) -> None:
    def error(code: int) -> HTTPError:
        return HTTPError(TESS.url, code, "MAST", Message(), None)

    with patch(
        "heimdall.worker.adapters.mast.urlopen",
        side_effect=[error(404), error(404), error(503), error(429)],
    ):
        assert search_products(TIC, sector=2) == ()
        with pytest.raises(InvalidInput):
            fetch_product(TESS, tmp_path)
        for _ in range(2):
            with pytest.raises(RetryableError):
                fetch_product(TESS, tmp_path)
