"""Read SPOC two-minute and Kepler DR25 short- and long-cadence light curves."""

from hashlib import sha256
from io import BytesIO
from math import isclose
from pathlib import Path

import numpy as np
from astropy.io import fits  # type: ignore[import-untyped]

from heimdall.core import (
    Cadence,
    DataProvenance,
    FluxColumn,
    InvalidInput,
    Mission,
    RawObservation,
    Target,
)


def read_fits(path: Path, *, flux: FluxColumn = FluxColumn.PDCSAP) -> RawObservation:
    """Read one local product without making any network requests."""
    return decode(path.read_bytes(), path.name, flux)


def decode(data: bytes, source: str, flux: FluxColumn) -> RawObservation:
    try:
        with fits.open(BytesIO(data), memmap=False) as hdus:
            primary = hdus[0].header
            table = hdus["LIGHTCURVE"]
            header = table.header
            mission = Mission(primary["TELESCOP"])
            release = int(primary["DATA_REL"])
            version = str(primary["PROCVER"])
            if mission == Mission.TESS:
                id_key, part_key, flags, reference, seconds = (
                    "TICID",
                    "SECTOR",
                    "QUALITY",
                    2457000,
                    120.0,
                )
                supported = (
                    version.lower().startswith("spoc") and int(primary[part_key]) > 0
                )
            else:
                id_key, part_key, flags, reference, seconds = (
                    "KEPLERID",
                    "QUARTER",
                    "SAP_QUALITY",
                    2454833,
                    58.849 if primary.get("OBSMODE") == "short cadence" else 1765.46,
                )
                supported = release == 25
            cadence = float(header["TIMEDEL"]) * 86400
            target_id = int(primary[id_key])
            if (
                not supported
                or target_id < 1
                or not isclose(cadence, seconds, abs_tol=0.1)
            ):
                raise InvalidInput("Unsupported light curve product or cadence")
            offset = float(header["BJDREFI"]) + float(header["BJDREFF"])
            if (
                header["TIMESYS"] != "TDB"
                or header["TIMEREF"] != "SOLARSYSTEM"
                or header["TIMEUNIT"] != "d"
                or offset != reference
            ):
                raise InvalidInput("Unexpected time system or mission reference")
            # MAST products can have CHECKSUM without DATASUM. Verify the
            # complete on-disk HDU, including its FITS block padding.
            for hdu in hdus:
                info = hdu.fileinfo()
                end = info["datLoc"] + info["datSpan"]
                if end > len(data):
                    raise InvalidInput("Truncated FITS product")
                if "CHECKSUM" in hdu.header:
                    block = memoryview(data)[info["hdrLoc"] : end]
                    words = np.frombuffer(block, dtype=">u4")
                    if int(words.sum(dtype=np.uint64)) % 0xFFFFFFFF:
                        raise InvalidInput("Invalid FITS checksum")
            column = flux.value
            errors = column + "_ERR"
            if table.columns[column].unit != "e-/s":
                raise InvalidInput("Expected flux in electrons per second")
            values = table.data
            error_values = None
            if errors in table.columns.names:
                if table.columns[errors].unit != "e-/s":
                    raise InvalidInput("Uncertainty unit does not match flux")
                error_values = values[errors]
            rows = tuple(
                Cadence(
                    float(t) + offset,
                    float(f),
                    None if error_values is None else float(error_values[i]),
                    int(q),
                )
                for i, (t, f, q) in enumerate(
                    zip(values["TIME"], values[column], values[flags], strict=True)
                )
            )
            return RawObservation(
                target=Target(mission, str(target_id)),
                provenance=DataProvenance(source, sha256(data).hexdigest()),
                sector_or_quarter=int(primary[part_key]),
                data_release=release,
                pipeline_version=version,
                flux_column=flux,
                cadence_seconds=cadence,
                exposure_seconds=cadence * float(header["DEADC"]),
                rows=rows,
            )
    except InvalidInput:
        raise
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise InvalidInput(f"Malformed FITS product {source}: {exc}") from exc
