#!/bin/bash
# Download the TREC 2021 snapshot of ClinicalTrials.gov into data/.
#
# The snapshot comes in five zips, about 1.8 GB in total. Parts that are already
# there are skipped, and an interrupted download resumes where it stopped.
# Needs curl and an internet connection.
#
# Usage:
#   ./download_data.sh        # all five parts
#   ./download_data.sh 2 3    # only some parts

# Stop at the first error, so a failed download is never treated as complete
set -euo pipefail

BASE_URL="http://www.trec-cds.org/2021_data"

# Build the path from this file's location so the script works from any directory
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$REPO_DIR/data"

# Download one part into data/, unless it is already there
download_part() {
    local part="$1"
    local zip_path="$DATA_DIR/part$part.zip"
    # Use another name until the file is complete, because put_data_in_sqlite.py
    # loads everything named part*.zip
    local partial_path="$zip_path.partial"

    if [[ -f "$zip_path" ]]; then
        echo "part $part: already downloaded"
        return
    fi

    echo "part $part: downloading"
    # -f fails on HTTP errors, -L follows redirects, "-C -" resumes a partial file.
    # curl also fails if the connection drops before the whole file has arrived.
    curl -fL -C - -o "$partial_path" "$BASE_URL/ClinicalTrials.2021-04-27.part$part.zip"
    mv "$partial_path" "$zip_path"
}

# With no arguments, download every part
if [[ $# -eq 0 ]]; then
    set -- 1 2 3 4 5
fi

# Check all the part numbers before downloading anything
for part in "$@"; do
    if [[ ! "$part" =~ ^[1-5]$ ]]; then
        echo "Unknown part '$part'. Choose from 1 to 5." >&2
        exit 1
    fi
done

mkdir -p "$DATA_DIR"
for part in "$@"; do
    download_part "$part"
done
