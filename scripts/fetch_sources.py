"""Download pinned source files into data/raw, verifying checksums before saving."""

import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import requests

DATA = Path(__file__).resolve().parents[1] / "data"


def fetch(filename: str, url: str, digest: str) -> None:
    target = DATA / "raw" / filename
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{filename}: local file differs, refusing to overwrite")
        print(f"Verified {filename}")
        return
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    payload = response.content
    if filename == "Dataset_5971.zip":
        # Keep only the original data archive, not scripts packaged by the publisher.
        with ZipFile(BytesIO(payload)) as archive:
            members = [p for p in archive.namelist() if Path(p).name == filename]
            if len(members) != 1:
                raise ValueError("Unexpected Mendeley archive layout")
            payload = archive.read(members[0])
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"{filename}: unexpected checksum, file not saved")
    with target.open("xb") as output:
        output.write(payload)
    print(f"Saved {filename}")


def main() -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    with (DATA / "sources.csv").open(encoding="utf-8", newline="") as manifest:
        for row in csv.DictReader(manifest):
            fetch(row["filename"], row["url"], row["sha256"])


if __name__ == "__main__":
    main()
