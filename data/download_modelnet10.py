"""Télécharge et décompresse ModelNet10 (environ 450 Mo) dans data/raw/.

Usage : python data/download_modelnet10.py
"""

import urllib.request
import zipfile
from pathlib import Path

URL = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
RAW = Path("data/raw")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / "ModelNet10").exists():
        print("ModelNet10 est déjà présent.")
        return
    archive = RAW / "ModelNet10.zip"
    if not archive.exists():
        print("Téléchargement de ModelNet10...")
        urllib.request.urlretrieve(URL, archive)
    print("Décompression...")
    with zipfile.ZipFile(archive) as z:
        z.extractall(RAW)
    archive.unlink()
    print("Terminé :", RAW / "ModelNet10")


if __name__ == "__main__":
    main()
