"""Kontrollera .xrns-filer: Renoise schema, samplingarna och instrumentnumren.
python tools/check_xrns.py "mapp med RenoiseSong67.xsd" låt.xrns ...      (kräver lxml och ffmpeg)"""
import subprocess
import sys
import zipfile

from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
schema = etree.XMLSchema(etree.parse(f"{sys.argv[1]}/RenoiseSong67.xsd"))
for path in sys.argv[2:]:
    z = zipfile.ZipFile(path)
    root = etree.fromstring(z.read("Song.xml"))
    ok = schema.validate(root)
    bad = [str(e)[:200] for e in list(schema.error_log)[:3]]
    ins = root.findall("Instruments/Instrument")
    files = [n for n in z.namelist() if n.startswith("SampleData/")]
    wanted = sum(len(i.findall("SampleGenerator/Samples/Sample")) for i in ins)
    top = max((int(e.text, 16) for e in root.iter("Instrument") if e.text and not len(e)), default=0)
    broken = 0
    for n in files[:: max(1, len(files) // 8)]:           # stickprov: ffmpeg kontrollerar även summorna
        r = subprocess.run(["ffmpeg", "-v", "error", "-err_detect", "crccheck+explode", "-i", "-", "-f", "null", "-"],
                           input=z.read(n), capture_output=True)
        broken += bool(r.returncode or r.stderr)
    tracks = root.find("Tracks")
    silent = sum(not any("MixerDevice" in d.tag for d in t.iterfind("FilterDevices/Devices/*")) for t in tracks)
    print(f"{path.split('/')[-1]}: schema {'ok' if ok else bad}, {len(ins)} instrument (högsta nr {top}), "
          f"samplingar {len(files)}/{wanted}, trasiga {broken}, spår utan mixer {silent}")
