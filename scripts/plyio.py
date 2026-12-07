"""Minimal reader/writer for binary little-endian Gaussian PLY files (any property list)."""
import numpy as np
T = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}


def read_ply(path):
    with open(path, "rb") as fh:
        head = b""
        while not head.endswith(b"end_header\n"): head += fh.readline()
        lines = head.decode().splitlines()
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        dt = np.dtype([(l.split()[2], "<" + T[l.split()[1]]) for l in lines if l.startswith("property")])
        return np.fromfile(fh, dt, n)


def write_ply(path, v):
    names = {"f4": "float", "f8": "double", "u1": "uchar", "i4": "int", "u4": "uint", "i2": "short", "u2": "ushort"}
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v) +
                  "".join("property %s %s\n" % (names[v.dtype[k].str[1:]], k) for k in v.dtype.names) + "end_header\n").encode())
        v.tofile(fh)
