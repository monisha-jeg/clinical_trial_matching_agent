"""Download the TREC 2021 snapshot of ClinicalTrials.gov into data/.

The snapshot comes in five zips, about 1.8 GB in total. Parts that are already
complete are skipped, and an interrupted download resumes where it stopped.
Needs curl (included with macOS and most Linux systems) and an internet connection.

Usage:
  python indexing/download_data.py              # all five parts
  python indexing/download_data.py --parts 2 3  # only some parts
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"

URL: str = "http://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part{part}.zip"
ALL_PARTS: list[int] = [1, 2, 3, 4, 5]


def download_part(part: int, data_dir: Path) -> None:
    """Download one zip into data_dir, unless a complete copy is already there."""
    zip_path = data_dir / f"part{part}.zip"
    # A zip's index is at its end, so is_zipfile also rejects cut-off downloads
    if zipfile.is_zipfile(zip_path):
        print(f"part {part}: already downloaded")
        return

    # Use another name until the file is complete, because put_data_in_sqlite.py
    # loads everything named part*.zip
    partial_path = data_dir / f"part{part}.zip.partial"
    if not zipfile.is_zipfile(partial_path):
        print(f"part {part}: downloading")
        # The server rejects Python's own downloader, so use curl.
        # -f fails on HTTP errors, -L follows redirects, "-C -" resumes
        command = ["curl", "-fL", "-C", "-", "-o", str(partial_path), URL.format(part=part)]
        result = subprocess.run(command)
        if result.returncode != 0 or not zipfile.is_zipfile(partial_path):
            raise SystemExit(f"part {part} is incomplete. Run the script again to resume.")
    partial_path.replace(zip_path)


def main() -> None:
    """Read the command line and download the requested parts one by one."""
    parser = argparse.ArgumentParser(description="Download the TREC 2021 trial zips.")
    parser.add_argument("--parts", type=int, nargs="+", choices=ALL_PARTS, default=ALL_PARTS)
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for part in args.parts:
        download_part(part, DATA_DIR)


if __name__ == "__main__":
    main()
