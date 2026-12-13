"""Minimal OVSS v1 reader — only the records this tool needs (header, 'I', 'C' skipped, 'F' skipped).

OVSS v1 wire format reference:
    header : char[4] "OVSS", u32 version (= 1)
    'C'    : camera record (we skip these — intrinsics aren't needed for IMU cal)
    'I'    : imu        f64 t, f64 wx wy wz [rad/s], f64 ax ay az [m/s^2], f64 temperature_c
    'F'    : frame      camera frame (we skip)
    'E'    : end of stream

All little-endian. One tag byte per record, no padding.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import BinaryIO, Iterator


MAGIC = b"OVSS"
VERSION = 1

_IMU_STRUCT = struct.Struct("<8d")  # t, wx, wy, wz, ax, ay, az, temperature_c
_CAMERA_FIXED = struct.Struct("<Iii4dI")  # cam, width, height, fx, fy, cx, cy, nd
_FRAME_FIXED = struct.Struct("<Idfqii")  # cam, t, exposure_s, sync_ns, width, height (both i32 per OVSS v1 spec)


@dataclass
class ImuSample:
    t: float
    wx: float
    wy: float
    wz: float
    ax: float
    ay: float
    az: float
    temperature_c: float


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    read = 0
    while read < n:
        chunk = fp.readinto(view[read:])
        if not chunk:
            raise EOFError(f"OVSS stream truncated: expected {n} bytes, got {read}")
        read += chunk
    return bytes(buf)


def _skip_camera(fp: BinaryIO) -> None:
    cam, width, height, fx, fy, cx, cy, nd = _CAMERA_FIXED.unpack(_read_exact(fp, _CAMERA_FIXED.size))
    _read_exact(fp, 8 * nd)  # distortion f64[nd]
    _read_exact(fp, 1)  # model u8
    _read_exact(fp, 8)  # readout_s f64
    (name_len,) = struct.unpack("<I", _read_exact(fp, 4))
    _read_exact(fp, name_len)


def _skip_frame(fp: BinaryIO) -> None:
    cam, t, exposure_s, sync_ns, width, height = _FRAME_FIXED.unpack(_read_exact(fp, _FRAME_FIXED.size))
    _read_exact(fp, width * height)  # pixels u8[width*height]


def read_imu_samples(fp: BinaryIO) -> Iterator[ImuSample]:
    """Yield every 'I' record in an OVSS v1 stream. Other records are skipped."""
    header = _read_exact(fp, 8)
    if header[:4] != MAGIC:
        raise ValueError(f"not an OVSS stream: magic={header[:4]!r}")
    (version,) = struct.unpack("<I", header[4:])
    if version != VERSION:
        raise ValueError(f"unsupported OVSS version: {version}")

    while True:
        tag = fp.read(1)
        if not tag:
            return
        if tag == b"I":
            yield ImuSample(*_IMU_STRUCT.unpack(_read_exact(fp, _IMU_STRUCT.size)))
        elif tag == b"C":
            _skip_camera(fp)
        elif tag == b"F":
            _skip_frame(fp)
        elif tag == b"E":
            return
        else:
            raise ValueError(f"unknown OVSS tag: {tag!r}")
