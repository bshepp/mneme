"""Carry an .npz file out of a cloud job through its log.

usage: transfer.py pack <file.npz>            # prints it as text lines
       transfer.py unpack <log> <file.npz>    # rebuilds it and checks its hash

In the output of `study.py starts`, voltages are kept to 1e-6 mV and Anion to
1e-9 mmol/L, far finer than any threshold of the study, so that starts
reaching one state compress well. Other files pass unchanged.
"""
import base64
import hashlib
import io
import lzma
import re
import sys
from pathlib import Path

import numpy as np

DIGITS = {"v_mV": 6, "anion": 9}
MARK = "@@"


def pack(path):
    buffer = io.BytesIO()
    with np.load(path) as f:
        # Uncompressed inside, so that lzma sees repeated rows.
        np.savez(buffer, **{k: np.round(f[k], DIGITS[k]) if k in DIGITS else f[k] for k in f.files})
    raw = buffer.getvalue()
    text = base64.b64encode(lzma.compress(raw, preset=9)).decode()
    lines = [text[k:k + 2000] for k in range(0, len(text), 2000)]
    print(f"{MARK}BEGIN {len(lines)} {hashlib.sha256(raw).hexdigest()}{MARK}")
    for k, line in enumerate(lines):
        print(f"{MARK}{k} {line}{MARK}")
    print(f"{MARK}END{MARK}", flush=True)


def unpack(log, out):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    count, digest = re.search(MARK + r"BEGIN (\d+) ([0-9a-f]{64})" + MARK, text).groups()
    parts = {int(k): x for k, x in re.findall(MARK + r"(\d+) ([A-Za-z0-9+/=]+)" + MARK, text)}
    missing = set(range(int(count))) - set(parts)
    if missing:
        raise SystemExit(f"{len(missing)} of {count} lines are missing from the log")
    raw = lzma.decompress(base64.b64decode("".join(parts[k] for k in range(int(count)))))
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit("the hash does not match")
    with np.load(io.BytesIO(raw)) as f:
        np.savez_compressed(out, **{k: f[k] for k in f.files})
        print(f"{out}: {len(f.files)} arrays, hash matches")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](*sys.argv[2:])
