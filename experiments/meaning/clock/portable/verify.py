"""Recreate both short tables using NumPy and the local source counts alone."""
from pathlib import Path
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent


def original(counts):
    n, y = counts[:, :1].astype("d"), counts[:, 1:].astype("d")
    # All-phase reader: unpenalized intercept, equal ridge penalty on 32 indicators.
    bias = (y / (n + 128)).sum(0) / (n / (n + 128)).sum()
    return np.rint(10000 * (y + 128 * bias) / (n + 128)).astype("<u2")


def reference(arm):
    old = HERE.parents[1]
    path = (old if arm == "W" else old / "wire") / (arm + ".u16")
    return np.fromfile(path, "<u2").reshape(32, 66)


def update(old, top):
    n, y = top[:, :1], top[:, 1:]
    p = old[:, :22].astype(float) / 10000
    return np.rint(10000 * ((y + 256 * p) / (n + 256))).astype("<u2")


def check(write=False):
    with np.load(HERE / "counts.npz") as z:
        every, top = z["all_rows"], z["hour"]
    for j, name in enumerate(("W", "C")):
        old = original(every[j])
        np.testing.assert_array_equal(old, reference(name))
        data = update(old, top[j])
        dest = HERE / (name + ".u16")
        if write:
            dest.write_bytes(data.tobytes())
        assert dest.read_bytes() == data.tobytes()
        print(name, int(every[j, :, 0].sum()), int(top[j, :, 0].sum()), "source rows, verified", data.nbytes, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    check(cli.parse_args().write)
