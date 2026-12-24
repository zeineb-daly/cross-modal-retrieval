"""Download Flickr8k (about 1.1 GB) into data/ and check the files.

Images are used for research purposes only and are not stored in this repository.
"""
import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
FILES = {
    "Flickr8k_text.zip": "bf6c1abcb8e4a833b7f922104de18627",
    "Flickr8k_Dataset.zip": "f18a1e2920de5bd84dae7cf08ec78978",
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    root = Path(parser.parse_args().data)
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = root / name
        if not path.exists() or md5(path) != checksum:
            print("downloading", name)
            urllib.request.urlretrieve(URL + name, path)
        if md5(path) != checksum:
            raise RuntimeError(f"{name} is corrupted, delete it and try again")
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
            if not all((root / m).exists() for m in members):
                z.extractall(root, members)
    n = len(list((root / "Flicker8k_Dataset").glob("*.jpg")))
    print(f"Flickr8k ready: {n} images")


if __name__ == "__main__":
    main()
