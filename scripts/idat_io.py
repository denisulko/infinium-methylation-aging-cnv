"""Pure-Python Illumina IDAT v3 Binary Reader & Writer for iScan Infinium BeadChips.

Implements the standard Illumina IDAT version 3 binary format:
  - 4-byte ASCII magic header ("IDAT")
  - int64 format version (3)
  - int32 field directory count
  - Field directory table: (uint16 field_code, int64 byte_offset)
  - Binary payload blocks:
      1000 : nSNPsRead (int32)
      102  : IlluminaID / Bead Address IDs (int32[n])
      103  : SD of bead intensities (uint16[n])
      104  : Mean fluorescence intensity (uint16[n])
      107  : NBeads per probe address (uint8[n])
      400  : Sentrix Barcode (length-prefixed ASCII string)
      401  : ChipType (length-prefixed ASCII string)
      402  : SentrixPosition (length-prefixed ASCII string)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np

IDAT_MAGIC = b"IDAT"
IDAT_VERSION = 3

FIELD_N_PROBES = 1000
FIELD_ILLUMINA_ID = 102
FIELD_SD = 103
FIELD_MEAN = 104
FIELD_N_BEADS = 107
FIELD_BARCODE = 400
FIELD_CHIP_TYPE = 401
FIELD_SENTRIX_POS = 402


@dataclass(frozen=True)
class IdatRecord:
    """In-memory representation of a single Illumina iScan channel IDAT file (_Red.idat or _Grn.idat)."""

    illumina_ids: np.ndarray  # int32
    mean_intensities: np.ndarray  # uint16
    sd_intensities: np.ndarray  # uint16
    n_beads: np.ndarray  # uint8
    barcode: str
    chip_type: str
    sentrix_position: str


def _encode_idat_string(text: str) -> bytes:
    """Encode an ASCII string using Illumina IDAT 1-byte length prefix."""
    raw = text.encode("ascii")
    if len(raw) > 255:
        raise ValueError(f"IDAT string exceeds 255 bytes: {text!r}")
    return struct.pack("<B", len(raw)) + raw


def _decode_idat_string(buf: bytes, offset: int) -> str:
    """Decode a 1-byte length-prefixed ASCII string from an IDAT binary buffer."""
    str_len = struct.unpack_from("<B", buf, offset)[0]
    return buf[offset + 1 : offset + 1 + str_len].decode("ascii")


def write_idat_v3(path: Path, record: IdatRecord) -> None:
    """Serialize an IdatRecord to a valid Illumina IDAT v3 binary file."""
    ids = np.asarray(record.illumina_ids, dtype="<i4")
    means = np.asarray(record.mean_intensities, dtype="<u2")
    sds = np.asarray(record.sd_intensities, dtype="<u2")
    beads = np.asarray(record.n_beads, dtype="<u1")

    n_probes = len(ids)
    if not (len(means) == len(sds) == len(beads) == n_probes):
        raise ValueError("All probe arrays in IdatRecord must have identical lengths.")

    field_payloads: list[tuple[int, bytes]] = [
        (FIELD_N_PROBES, struct.pack("<i", n_probes)),
        (FIELD_ILLUMINA_ID, ids.tobytes()),
        (FIELD_SD, sds.tobytes()),
        (FIELD_MEAN, means.tobytes()),
        (FIELD_N_BEADS, beads.tobytes()),
        (FIELD_BARCODE, _encode_idat_string(record.barcode)),
        (FIELD_CHIP_TYPE, _encode_idat_string(record.chip_type)),
        (FIELD_SENTRIX_POS, _encode_idat_string(record.sentrix_position)),
    ]

    header_size = 4 + 8 + 4  # magic + version + field_count
    directory_size = len(field_payloads) * (2 + 8)  # (uint16 code, int64 offset)
    current_offset = header_size + directory_size

    directory_bytes = bytearray()
    payload_bytes = bytearray()
    for code, data in field_payloads:
        directory_bytes.extend(struct.pack("<Hq", code, current_offset))
        payload_bytes.extend(data)
        current_offset += len(data)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(IDAT_MAGIC)
        fh.write(struct.pack("<q", IDAT_VERSION))
        fh.write(struct.pack("<i", len(field_payloads)))
        fh.write(directory_bytes)
        fh.write(payload_bytes)


def read_idat_v3(path: Path) -> IdatRecord:
    """Parse an Illumina IDAT v3 binary file into an IdatRecord."""
    buf = path.read_bytes()
    if len(buf) < 16 or buf[:4] != IDAT_MAGIC:
        raise ValueError(f"Invalid IDAT file magic header in {path}")

    version = struct.unpack_from("<q", buf, 4)[0]
    if version != IDAT_VERSION:
        raise ValueError(f"Unsupported IDAT version {version} in {path}; expected {IDAT_VERSION}")

    field_count = struct.unpack_from("<i", buf, 12)[0]
    offsets: dict[int, int] = {}
    cursor = 16
    for _ in range(field_count):
        code, byte_offset = struct.unpack_from("<Hq", buf, cursor)
        offsets[code] = byte_offset
        cursor += 10

    n_probes = struct.unpack_from("<i", buf, offsets[FIELD_N_PROBES])[0]
    ids = np.frombuffer(buf, dtype="<i4", count=n_probes, offset=offsets[FIELD_ILLUMINA_ID]).copy()
    sds = np.frombuffer(buf, dtype="<u2", count=n_probes, offset=offsets[FIELD_SD]).copy()
    means = np.frombuffer(buf, dtype="<u2", count=n_probes, offset=offsets[FIELD_MEAN]).copy()
    beads = np.frombuffer(buf, dtype="<u1", count=n_probes, offset=offsets[FIELD_N_BEADS]).copy()

    barcode = _decode_idat_string(buf, offsets[FIELD_BARCODE]) if FIELD_BARCODE in offsets else "UNKNOWN"
    chip_type = _decode_idat_string(buf, offsets[FIELD_CHIP_TYPE]) if FIELD_CHIP_TYPE in offsets else "UNKNOWN"
    sentrix_pos = _decode_idat_string(buf, offsets[FIELD_SENTRIX_POS]) if FIELD_SENTRIX_POS in offsets else "UNKNOWN"

    return IdatRecord(
        illumina_ids=ids,
        mean_intensities=means,
        sd_intensities=sds,
        n_beads=beads,
        barcode=barcode,
        chip_type=chip_type,
        sentrix_position=sentrix_pos,
    )
