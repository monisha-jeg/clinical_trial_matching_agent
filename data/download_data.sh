#!/bin/bash
# Download the trials and the TREC 2022 patients and judgments into data/.
#
# The trials are the ClinicalTrials.gov snapshot used by TREC 2021 and 2022. It
# comes in five zips, about 1.8 GB in total. Files that are already there are
# skipped, and an interrupted download resumes where it stopped. The 2021 patients
# and judgments are not included, because put_patients_in_sqlite.py gets them.
# Needs curl and an internet connection.
#
# Usage:
#   ./data/download_data.sh        # everything
#   ./data/download_data.sh 2 3    # only some of the trial zips, plus the 2022 files

# Stop at the first error, so a failed download is never treated as complete
set -euo pipefail

TRIALS_URL="http://www.trec-cds.org/2021_data"
PATIENTS_2022_URL="https://www.trec-cds.org/topics2022.xml"
JUDGMENTS_2022_URL="https://trec.nist.gov/data/trials/qrels2022.txt"

# Build the path from this file's location (this script lives in data/) so it works from any directory
DATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Download one URL into data/ under the given name, unless it is already there
download_file() {
    local url="$1"
    local file_name="$2"
    local file_path="$DATA_DIR/$file_name"
    # Use another name until the file is complete, because put_trials_in_sqlite.py
    # loads everything named part*.zip
    local partial_path="$file_path.partial"

    if [[ -f "$file_path" ]]; then
        echo "$file_name: already downloaded"
        return
    fi

    echo "$file_name: downloading"
    # -f fails on HTTP errors, -L follows redirects, "-C -" resumes a partial file.
    # curl also fails if the connection drops before the whole file has arrived.
    curl -fL -C - -o "$partial_path" "$url"
    mv "$partial_path" "$file_path"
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
    download_file "$TRIALS_URL/ClinicalTrials.2021-04-27.part$part.zip" "part$part.zip"
done

download_file "$PATIENTS_2022_URL" "topics2022.xml"
download_file "$JUDGMENTS_2022_URL" "qrels2022.txt"
