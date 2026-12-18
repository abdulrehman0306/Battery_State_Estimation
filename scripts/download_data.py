"""Download the raw battery data used in this project.

Two datasets are used:

1. LG 18650HG2 cell tests from McMaster University (Kollmeyer et al.),
   Mendeley Data, DOI 10.17632/cp3473x7xv.3, licence CC BY 4.0.
   This script downloads it automatically: only the original MATLAB (.mat)
   test files (about 120 MB) plus the two description files. The same
   tests are also offered as .csv files (about 640 MB), which we skip
   because they hold the same measurements.

2. KIT cyclic and calendar ageing data of 228 LG INR18650HG2 cells
   (Luh and Blank), RADAR4KIT, DOI 10.35097/1969 ("result data",
   about 333 MB), licence CC BY 4.0. The repository asks the user to
   accept its terms of use in the browser before the download starts,
   so this part is a manual step. Stage 6 also uses one file of the KIT
   log data (DOI 10.35097/kww7jv8ajuvchcah, 7.1 GB). Run this script with
   --ageing-help to print the steps.

Usage (from the repository folder):
    python scripts/download_data.py            download the LG data
    python scripts/download_data.py --ageing-help
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
LG_DIR = REPO_DIR / "data" / "raw" / "lg_hg2"
AGEING_DIR = REPO_DIR / "data" / "raw" / "kit_ageing"

MENDELEY_DATASET_ID = "cp3473x7xv"
MENDELEY_VERSION = 3
MENDELEY_API = "https://data.mendeley.com/public-api/datasets"
ORIGINAL_FOLDER_NAME = "LG_HG2_Original_Dataset_McMasterUniversity_Jan_2020"

# A plain client name; the public API does not need any account details.
USER_AGENT = "battery-state-estimation-download/1.0"


def get_json(url):
    """Read a URL and return the parsed JSON answer."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def sha256_of_file(path):
    """Return the SHA-256 checksum of a file as a hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url, target_path, expected_sha256):
    """Download one file and check its checksum.

    The file is first written under a temporary name, so a broken
    download never looks like a finished file.
    """
    temporary_path = target_path.with_name(target_path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, open(temporary_path, "wb") as f:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            f.write(block)

    if expected_sha256 and sha256_of_file(temporary_path) != expected_sha256:
        temporary_path.unlink()
        raise RuntimeError(f"Checksum does not match for {target_path.name}")
    temporary_path.replace(target_path)


def folder_paths(folders):
    """Turn the Mendeley folder list into {folder_id: 'parent/child'}."""
    by_id = {folder["id"]: folder for folder in folders}
    paths = {}
    for folder_id in by_id:
        parts = []
        current_id = folder_id
        while current_id in by_id:
            parts.append(by_id[current_id]["name"])
            current_id = by_id[current_id].get("parent_id")
        paths[folder_id] = "/".join(reversed(parts))
    return paths


def download_lg_data():
    """Download the original LG HG2 .mat files into data/raw/lg_hg2/<temperature>/."""
    # The dataset record (without a version parameter) lists the files of
    # the latest version. Stop if that is no longer the version this
    # project was built on, so nobody works on different data by accident.
    dataset = get_json(f"{MENDELEY_API}/{MENDELEY_DATASET_ID}")
    if dataset["version"] != MENDELEY_VERSION:
        raise RuntimeError(f"Expected dataset version {MENDELEY_VERSION}, "
                           f"the server now offers version {dataset['version']}")
    folders = get_json(f"{MENDELEY_API}/{MENDELEY_DATASET_ID}/folders/{MENDELEY_VERSION}")
    paths = folder_paths(folders)

    # Keep only the original test files (.mat) and the two description
    # files. The "Prepared" folder and the example MATLAB script belong to
    # the authors' own neural network study and are not needed here.
    wanted = []
    for file_info in dataset["files"]:
        folder = paths.get(file_info.get("folder_id"), "")
        if not folder.startswith(ORIGINAL_FOLDER_NAME):
            continue
        name = file_info["filename"]
        is_description = name.endswith((".txt", ".pdf"))
        if name.endswith(".mat") or is_description:
            sub_folder = folder[len(ORIGINAL_FOLDER_NAME):].strip("/")
            wanted.append((sub_folder, file_info))

    total_mb = sum(info["size"] for _, info in wanted) / 1e6
    print(f"LG HG2 data: {len(wanted)} files, {total_mb:.0f} MB in total")

    downloaded_count = 0
    for sub_folder, file_info in wanted:
        target_dir = LG_DIR / sub_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / file_info["filename"]
        details = file_info["content_details"]

        # Skip files that are already there and complete, so the script
        # can be run again after an interrupted download.
        if target_path.exists() and target_path.stat().st_size == file_info["size"]:
            continue

        print(f"  downloading {sub_folder}/{file_info['filename']}")
        download_file(details["download_url"], target_path, details.get("sha256_hash"))
        downloaded_count += 1
        time.sleep(0.2)  # be polite to the server

    # Keep a copy of the file list with checksums, so anyone can check
    # later that they have the same files.
    manifest = [
        {"folder": sub, "filename": info["filename"], "size_bytes": info["size"],
         "sha256": info["content_details"].get("sha256_hash")}
        for sub, info in wanted
    ]
    with open(LG_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"doi": dataset["doi"]["id"], "licence": dataset["data_licence"]["short_name"],
                   "files": manifest}, f, indent=1)
    print(f"Done: {downloaded_count} new files, all files are in {LG_DIR}")


def print_ageing_help():
    """Print the manual steps for the KIT ageing data."""
    print(f"""
KIT ageing data (manual download, because the website asks you to accept its terms):

 1. Open https://doi.org/10.35097/1969 in your browser
    (title: "Comprehensive battery aging dataset ... version 2: result data").
 2. Click "Download (333.4 MB)" and accept the RADAR4KIT terms of use.
 3. Save the downloaded file "10.35097-1969.tar" into this folder:
       {AGEING_DIR}
    Do not unpack it yourself; the loading code in this project does that.

 For Stage 6 (SOC estimation on aged cells) one file of the KIT log data
 is also needed (DOI 10.35097/kww7jv8ajuvchcah, 7.1 GB, CC BY 4.0):
 4. Open https://doi.org/10.35097/kww7jv8ajuvchcah, click the "Content" tab
    and download only "cell_log_age_ultracompr.7z".
 5. Save it into this folder:
       {AGEING_DIR / "log_age"}
""")


def main():
    parser = argparse.ArgumentParser(description="Download the raw battery data.")
    parser.add_argument("--ageing-help", action="store_true",
                        help="print the manual steps for the KIT ageing data")
    arguments = parser.parse_args()

    if arguments.ageing_help:
        print_ageing_help()
        return 0

    download_lg_data()
    print_ageing_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
