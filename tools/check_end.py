"""Visa hur mycket av slutet på en modul som saknar anslag.   python tools/check_end.py modul.xm ..."""
import struct
import sys

sys.stdout.reconfigure(encoding="utf-8")
for path in sys.argv[1:]:
    b = open(path, "rb").read()
    length, restart, chans, npat = struct.unpack("<HHHH", b[64:72])
    order, o, pats = b[80:80 + length], 336, []
    for _ in range(npat):
        rows, size = struct.unpack("<HH", b[o + 5:o + 9])
        p, last = o + 9, -1
        for r in range(rows):
            for _c in range(chans):
                m = b[p]
                if m & 128:
                    note = b[p + 1] if m & 1 else 0
                    p += 1 + bin(m & 31).count("1")
                else:
                    note = m
                    p += 5
                if 0 < note < 97:
                    last = r
        pats.append((rows, last))
        o += 9 + size
    total = sum(pats[i][0] for i in order)
    empty = 0
    for i in reversed(order):
        rows, last = pats[i]
        empty += rows - 1 - last
        if last >= 0:
            break
    print(f"{path.split('/')[-1]}: {length} mönster, {total} rader, omstart {restart}, {empty} rader utan anslag på slutet")
