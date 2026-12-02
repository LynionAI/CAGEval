"""Selective reader for the uncompressed little-endian MATLAB 5 structs in ds003825 v1.2.0.

Skips ICA, urevent, and entire time series; keeps true resampled marker timing, boundaries and channels.
"""

import mmap
import re
import struct

SCALAR_DTYPES = {1: "<b", 2: "<B", 3: "<h", 4: "<H", 5: "<i", 6: "<I", 7: "<f", 9: "<d"}


def tag(buf, index):
    kind, size = struct.unpack_from("<II", buf, index)
    small = kind >> 16
    if small:
        if small > 4:
            raise ValueError("Invalid packed MAT element")
        return kind & 0xFFFF, index + 4, small, index + 8
    return kind, index + 8, size, index + 8 + ((size + 7) // 8) * 8


def matrix(buf, index):
    kind, start, size, end = tag(buf, index)
    if kind != 14:
        raise ValueError("Expected an uncompressed MATLAB matrix (miMATRIX)")
    _, flag, _, pos = tag(buf, start)
    mx_type = struct.unpack_from("<I", buf, flag)[0] & 255
    _, dim, nbytes, pos = tag(buf, pos)
    dimensions = struct.unpack_from("<" + "i" * (nbytes // 4), buf, dim)
    _, name, nbytes, pos = tag(buf, pos)
    return mx_type, dimensions, buf[name : name + nbytes].decode(), pos, end


def scalar(buf, index):
    kind, dims, _, pos, _ = matrix(buf, index)
    if not all(dims):
        return None
    t, ptr, n, _ = tag(buf, pos)
    if kind == 4:
        enc = {16: "utf8", 2: "latin1", 4: "utf-16le", 17: "utf-16le", 18: "utf-32le"}
        return buf[ptr : ptr + n].decode(enc[t])
    if dims != (1, 1):
        raise ValueError("Scalar metadata field has unexpected dimensions")
    return struct.unpack_from(SCALAR_DTYPES[t], buf, ptr)[0]


def struct_fields(buf, index):
    kind, dims, name, pos, end = matrix(buf, index)
    assert kind == 2 and len(dims) == 2
    _, ptr, _, pos = tag(buf, pos)
    width = struct.unpack_from("<i", buf, ptr)[0]
    _, ptr, nbytes, pos = tag(buf, pos)
    names = [
        buf[j : j + width].split(b"\0")[0].decode()
        for j in range(ptr, ptr + nbytes, width)
    ]
    return names, dims[0] * dims[1], pos


def read_set_header(path, wanted_markers):
    result = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        assert buf[126:128] == b"IM" and matrix(buf, 128)[2] == "EEG"
        names, num, pos = struct_fields(buf, 128)
        assert num == 1
        for name in names:
            if name in ("nbchan", "srate", "pnts", "data", "ref", "trials"):
                result[name] = scalar(buf, pos)
            if name in ("chanlocs", "event"):
                fields, num_rows, cell = struct_fields(buf, pos)
                channels = []
                events = {}
                boundaries = []
                for _ in range(num_rows):
                    record = {}
                    for field in fields:
                        if field in ("labels", "type", "bvmknum", "latency"):
                            record[field] = scalar(buf, cell)
                        cell = tag(buf, cell)[-1]
                    if name == "chanlocs":
                        channels.append(record["labels"])
                    elif record["type"] == "boundary":
                        boundaries.append(record["latency"] - 1)
                    elif record["bvmknum"] in wanted_markers:
                        assert re.fullmatch(r"[ES]\s*1", record["type"])
                        assert record["bvmknum"] not in events
                        events[record["bvmknum"]] = record["latency"] - 1
                if name == "chanlocs":
                    result["channels"] = channels
                else:
                    result.update(onsets=events, boundaries=boundaries)
            pos = tag(buf, pos)[-1]
    assert set(result["onsets"]) == wanted_markers
    return result
