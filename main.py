#!/usr/bin/env python3
"""The Penguin on the Night Shift at the Tiny Lighthouse.

A make.fun one-image entry (1024x1024 JPEG, under 1 MiB).

The picture shows a baby penguin bundled in a knitted red scarf standing
watch on the snow beneath green and violet auroras. Beside it glows a
tiny red-and-white striped lighthouse with a steaming red mug of cocoa
by the door, while two little sailboats drift off to sleep nearby.

The penguin portrait was generated with an image model from the prompt
(a baby penguin in a red scarf under the aurora), and the tiny
lighthouse, keeper's mug of cocoa, and sleepy sailboats were composited
into the frame so the whole night-shift story reads in a single glance.

This script validates ``entry.jpg`` (existence, JPEG magic bytes, the
1 MiB size cap, and 1024x1024 dimensions from the SOF0/SOF2 segment)
and copies it to ``/output/entry.png`` for the make.fun judge, falling
back to ``./output/entry.png`` if ``/output`` is not writable.
"""

from __future__ import annotations

import os
import shutil
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
ENTRY_SOURCE = REPO_ROOT / "entry.jpg"
OUTPUT_NAME = "entry.png"
PRIMARY_OUTPUT_DIR = Path("/output")
MAX_SIZE_BYTES = 1_048_576  # 1 MiB
JPEG_MAGIC = b"\xff\xd8\xff"
EXPECTED_DIMENSIONS = (1024, 1024)
SOF_MARKERS = frozenset({0xC0, 0xC2})  # SOF0 (Baseline DCT), SOF2 (Progressive DCT)


def read_jpeg_dimensions(path: Path) -> tuple[int, int]:
    """Parse ``(width, height)`` from a JPEG's SOF0/SOF2 segment."""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        fh.seek(0)

        soi = fh.read(2)
        if soi != b"\xff\xd8":
            raise ValueError(
                f"entry image is not a JPEG (unexpected SOI bytes: {soi.hex()!r})"
            )

        while True:
            byte = fh.read(1)
            if not byte:
                raise ValueError(f"JPEG is missing a SOF0/SOF2 segment: {path}")
            if byte != b"\xff":
                raise ValueError(
                    f"malformed JPEG marker stream in {path} "
                    f"(expected 0xFF, got 0x{byte[0]:02X})"
                )

            while byte == b"\xff":
                byte = fh.read(1)
                if not byte:
                    raise ValueError(f"truncated JPEG marker in {path}")

            marker = byte[0]
            if marker == 0x00:
                raise ValueError(
                    f"unexpected byte-stuffed 0xFF00 outside entropy data in {path}"
                )
            if marker == 0xD8:
                raise ValueError(
                    f"unexpected duplicate SOI marker (0xFFD8) in {path}"
                )
            if marker in (0xD9, 0xDA):
                raise ValueError(
                    f"JPEG is missing a SOF0/SOF2 segment before 0xFF{marker:02X}: {path}"
                )
            if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                # Standalone markers without a length field (TEM, RST0-RST7).
                continue

            length_bytes = fh.read(2)
            if len(length_bytes) < 2:
                raise ValueError(
                    f"truncated JPEG segment length for 0xFF{marker:02X} in {path}"
                )
            (segment_length,) = struct.unpack(">H", length_bytes)
            if segment_length < 2:
                raise ValueError(
                    f"invalid JPEG segment length {segment_length} "
                    f"for 0xFF{marker:02X} in {path}"
                )

            payload_length = segment_length - 2
            if fh.tell() + payload_length > file_size:
                raise ValueError(
                    f"truncated JPEG segment payload for 0xFF{marker:02X} in {path}"
                )

            if marker in SOF_MARKERS:
                if payload_length < 5:
                    raise ValueError(
                        f"truncated SOF segment (0xFF{marker:02X}, "
                        f"length {segment_length}) in {path}"
                    )
                sof_header = fh.read(5)
                if len(sof_header) < 5:
                    raise ValueError(
                        f"truncated SOF segment payload for 0xFF{marker:02X} in {path}"
                    )
                _precision, height, width = struct.unpack(">BHH", sof_header)
                return width, height

            fh.seek(payload_length, os.SEEK_CUR)


def validate_entry(path: Path) -> int:
    """Verify that ``path`` exists, is a 1024x1024 JPEG (SOF0/SOF2), and is <= 1 MiB.

    Returns the file size in bytes.
    """
    if not path.exists():
        raise FileNotFoundError(f"entry image not found: {path}")
    if not path.is_file():
        raise ValueError(f"entry image is not a regular file: {path}")

    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"entry image is empty: {path}")
    if size > MAX_SIZE_BYTES:
        raise ValueError(
            f"entry image is {size} bytes, exceeding the {MAX_SIZE_BYTES}-byte (1 MiB) limit"
        )

    with path.open("rb") as fh:
        header = fh.read(len(JPEG_MAGIC))
    if header != JPEG_MAGIC:
        raise ValueError(
            f"entry image is not a JPEG (unexpected magic bytes: {header.hex()!r})"
        )

    width, height = read_jpeg_dimensions(path)
    expected_width, expected_height = EXPECTED_DIMENSIONS
    if (width, height) != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"entry image dimensions are {width}x{height}, "
            f"expected {expected_width}x{expected_height}"
        )

    return size


def copy_to_output(
    source: Path,
    primary_dir: Path = PRIMARY_OUTPUT_DIR,
    fallback_dir: Path | None = None,
    filename: str = OUTPUT_NAME,
) -> Path:
    """Copy ``source`` to ``primary_dir/filename``, falling back to ``./output``."""
    target_dirs = (
        primary_dir,
        fallback_dir if fallback_dir is not None else Path.cwd() / "output",
    )
    last_error: OSError | None = None

    for out_dir in target_dirs:
        destination = out_dir / filename
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        except OSError as exc:
            last_error = exc
            continue
        return destination

    assert last_error is not None
    raise last_error


def main() -> int:
    try:
        size = validate_entry(ENTRY_SOURCE)
        destination = copy_to_output(ENTRY_SOURCE)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {destination} ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
