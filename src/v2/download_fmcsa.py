"""Resumable downloader for FMCSA open-data (Socrata) datasets.

Pages through a dataset in ascending order of a unique numeric key and writes numbered
CSV parts plus a progress file, so an interrupted run continues where it stopped.

Usage:
    python -m src.v2.download_fmcsa 876r-jsdb data/raw/inspection_violations insp_violation_id

876r-jsdb is "Vehicle Inspections and Violations": one row per violation, keyed by
inspection_id. It covers the same rolling three-year window as the inspection file
(fx4q-ay7w), so it supplies violation codes for all of 2024. The SMS violation file
only starts in late October 2024.
"""

import csv
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://data.transportation.gov/resource/{dataset}.csv"
BATCH = 50_000
RETRIES = 6


def fetch(dataset, key, after):
    params = {"$order": key, "$limit": str(BATCH)}
    if after is not None:
        params["$where"] = f"{key} > {int(after)}"
    url = BASE.format(dataset=dataset) + "?" + urllib.parse.urlencode(params)
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return response.read().decode("utf-8")
        except Exception as error:  # network hiccups and 5xx responses
            wait = 10 * (attempt + 1)
            print(f"retry {attempt + 1}/{RETRIES} after error: {error}; waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def main(dataset, out_dir, key):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "download_progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "dataset": dataset, "key": key, "batch_size": BATCH, "part": 0, "rows": 0, "last_key": None, "finished": False,
    }
    if progress.get("finished"):
        print(f"already finished: {progress['rows']:,} rows in {progress['part']} parts")
        return
    while True:
        text = fetch(dataset, key, progress["last_key"])
        rows = list(csv.reader(io.StringIO(text)))
        header, body = rows[0], rows[1:]
        if not body:
            progress["finished"] = True
            progress_path.write_text(json.dumps(progress, indent=2))
            print(f"finished: {progress['rows']:,} rows in {progress['part']} parts", flush=True)
            return
        id_index = header.index(key)
        progress["part"] += 1
        part_path = out / f"part_{progress['part']:05d}.csv"
        tmp = part_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(body)
        tmp.replace(part_path)
        progress["rows"] += len(body)
        progress["last_key"] = int(body[-1][id_index])
        progress_path.write_text(json.dumps(progress, indent=2))
        print(f"part {progress['part']}: {progress['rows']:,} rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
