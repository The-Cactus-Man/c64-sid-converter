"""Räkna anslag som inte ligger på början av en rad (EDx, i Renoise Qxx).   python tools/check_delays.py modul.xm ..."""
import struct
import sys

sys.stdout.reconfigure(encoding="utf-8")
for path in sys.argv[1:]:
    b = open(path, "rb").read()
    length, _, chans, npat = struct.unpack("<HHHH", b[64:72])
    order, o, found, notes = b[80:80 + length], 336, {}, 0
    for i in range(npat):
        rows, size = struct.unpack("<HH", b[o + 5:o + 9])
        p = o + 9
        for r in range(rows):
            for c in range(chans):
                v = [0] * 5
                m = b[p]
                p += 1
                if m & 128:
                    for k in range(5):
                        if m >> k & 1:
                            v[k] = b[p]
                            p += 1
                else:
                    v = [m, *b[p:p + 4]]
                    p += 4
                notes += 0 < v[0] < 97
                if v[3] == 0xE and v[4] >> 4 == 0xD:
                    found.setdefault(i, []).append((r, c + 1))
        o += 9 + size
    where = [(f"mönster {pos}", found[i][:3]) for pos, i in enumerate(order) if i in found]
    print(f"{path.split('/')[-1]}: {sum(map(len, found.values()))} av {notes} anslag fördröjda", where[:5])
