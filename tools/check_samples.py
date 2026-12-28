"""Leta efter spikar i början och hack i slingan i en moduls samplingar.   python tools/check_samples.py modul.xm ..."""
import struct
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
for path in sys.argv[1:]:
    b = open(path, "rb").read()
    npat, nins = struct.unpack("<HH", b[70:74])
    o = 336
    for _ in range(npat):
        o += 9 + struct.unpack("<H", b[o + 7:o + 9])[0]
    bad, count, peak, start = [], 0, 0, 0
    for i in range(1, nins + 1):
        size, ns = struct.unpack("<I", b[o:o + 4])[0], struct.unpack("<H", b[o + 27:o + 29])[0]
        o += size
        heads = [struct.unpack("<IIIBbBBb", b[o + 40 * k:o + 40 * k + 17]) for k in range(ns)]
        o += 40 * ns
        for k, (ln, ls, ll, _, _, typ, _, _) in enumerate(heads):
            x = np.cumsum(np.frombuffer(b[o:o + ln], np.int16).astype(np.int64)).astype(np.int16).astype(float)
            o += ln
            count += 1
            peak = max(peak, abs(x).max())
            start = max(start, abs(x[0]))
            if len(x) <= 100:
                continue
            head, rest = abs(x[:100]).max(), abs(x[100:]).max() + 1
            if head > 1.6 * rest:
                bad.append(f"instr {i} sampling {k + 1}: spik x{head / rest:.1f}")
            if typ & 3:
                s, e = ls // 2, (ls + ll) // 2
                seam = abs(x[s] - x[e - 1])
                if seam > 1.5 * abs(np.diff(x[s:e])).max() + 200:
                    bad.append(f"instr {i} sampling {k + 1}: hack i slingan {seam:.0f}")
    print(f"{path.split('/')[-1]}: {count} samplingar, toppnivå {peak:.0f}, största startvärde {start:.0f}, {len(bad)} fel", bad[:6])
