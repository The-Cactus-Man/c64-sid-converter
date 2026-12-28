"""Räkna toner som hänger kvar i modulen fast stämman tagits över.   python tools/check_hanging.py låt.sid ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sidconvert import xm
from sidconvert.analyze import analyze
from sidconvert.sidfile import SidFile, capture

sys.stdout.reconfigure(encoding="utf-8")
for path in sys.argv[1:]:
    log = capture(SidFile.read(path), seconds=400)
    song = analyze(SidFile.read(path), log)
    chans = xm.allocate_channels(song)
    fpr, speed, bpm = xm.tempo(song)
    rows, lost, _ = xm._build_rows(song, chans, log.clock, fpr, speed, bpm)
    if lost and speed % 2 == 0:                   # täta partier skrivs med dubbla rader
        fpr, speed = fpr / 2, speed // 2
        rows = xm._build_rows(song, chans, log.clock, fpr, speed, bpm)[0]
    home = {id(n): ci for ci, ch in enumerate(chans) for n in ch["notes"]}
    following = {(n.voice, n.start): n for i in song.instruments for n in i.notes}
    bad = []
    for ci, ch in enumerate(chans):
        for n in ch["notes"]:
            nxt = following.get((n.voice, n.end))
            r = int(song.to_step(n.end) * song.grid / fpr + 0.01)
            if nxt is None or home[id(nxt)] == ci or r >= len(rows):
                continue
            # ett nytt anslag eller volym 0 senast en rad efter övertagandet
            if not any(c.vol == 0x10 or c.inst for c in (rows[x][ci] for x in range(r, min(r + 2, len(rows))))):
                bad.append((ci + 1, r))
    print(f"{Path(path).stem}: {len(bad)} kvarhängande", bad[:5])
