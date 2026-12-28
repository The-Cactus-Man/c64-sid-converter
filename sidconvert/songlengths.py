"""Slår upp låtlängder i HVSC:s Songlengths.md5."""
import hashlib
import os
from pathlib import Path


def _seconds(text):
    m, s = text.split("(")[0].split(":")
    return int(m) * 60 + float(s)


def find_database(sid_path, given=None):
    """Angiven fil, miljövariabeln SID_SONGLENGTHS, eller HVSC-mappen som låten ligger i."""
    if given and not Path(given).is_file():
        raise ValueError(f"cannot find {given}")
    places = [given, os.environ.get("SID_SONGLENGTHS")]
    places += [p / "DOCUMENTS" / "Songlengths.md5" for p in Path(sid_path).resolve().parents]
    return next((Path(p) for p in places if p and Path(p).is_file()), None)


def lookup(sid_path, song, songs, database):
    """(sekunder, hur den hittades) eller None. Först på innehåll, sedan på kompositörsmapp/filnamn,
    eftersom äldre versioner av en fil har en annan md5."""
    p = Path(sid_path).resolve()
    digest = hashlib.md5(p.read_bytes()).hexdigest()
    name = f"/{p.parent.name}/{p.name}".lower()
    by_name, current = [], ""
    with open(database, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if line.startswith(";"):
                current = line[1:].strip().lower()
            elif "=" in line:
                key, value = line.split("=", 1)
                if key.lower() == digest:
                    times = value.split()
                    return (_seconds(times[song - 1]), "md5") if song <= len(times) else None
                if current.endswith(name):
                    by_name.append(value.split())
    if len(by_name) == 1 and song <= len(by_name[0]):
        same = len(by_name[0]) == songs
        # med ett annat antal underlåtar är bara den första säkert samma låt
        if same or song == 1:
            return _seconds(by_name[0][song - 1]), "file name" if same else "file name, other version of the file"
    return None
