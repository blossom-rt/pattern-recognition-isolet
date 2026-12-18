# -*- coding: utf-8 -*-
"""Download and unpack the UCI ISOLET (#54) dataset into experiments/isolet/.
下载并解压 UCI ISOLET（#54）数据集到 experiments/isolet/。

Usage / 用法:
    python scripts/download_data.py
"""

import io
import os
import subprocess
import sys
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_DIR = os.path.join(REPO_ROOT, "experiments", "isolet")
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/54/isolet.zip"
EXPECTED_ROWS = {
    "isolet1+2+3+4.data": 6238,
    "isolet5.data": 1559,
}


def check_existing() -> bool:
    """Return True if both .data files exist with expected row counts."""
    for fname, n_rows in EXPECTED_ROWS.items():
        path = os.path.join(TARGET_DIR, fname)
        if not os.path.isfile(path):
            return False
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            count = sum(1 for line in f if line.strip())
        if count != n_rows:
            print(f"[warn] {fname}: expected {n_rows} rows, found {count}")
            return False
    return True


def _try_uncompress_z(z_path: str, out_path: str) -> bool:
    """Try decompressing legacy Unix .Z archives using system tools if available."""
    for cmd in (["gzip", "-dc", z_path], ["uncompress", "-c", z_path], ["7z", "e", "-so", z_path]):
        try:
            res = subprocess.run(cmd, capture_output=True, check=True)
            if res.stdout:
                with open(out_path, "wb") as f:
                    f.write(res.stdout)
                return True
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    return False


def main() -> int:
    os.makedirs(TARGET_DIR, exist_ok=True)
    if check_existing():
        print(f"[ok] ISOLET dataset already present and verified in {TARGET_DIR}")
        return 0

    print(f"[info] Downloading UCI ISOLET archive from {UCI_ZIP_URL} ...")
    try:
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as resp:
            raw_zip = resp.read()
    except Exception as exc:
        print(f"[error] Download failed: {exc}")
        print("[hint] Please download manually from https://archive.ics.uci.edu/dataset/54/isolet")
        print(f"       and extract isolet1+2+3+4.data & isolet5.data into: {TARGET_DIR}")
        return 1

    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        for member in zf.namelist():
            base = os.path.basename(member)
            if base in EXPECTED_ROWS:
                out_path = os.path.join(TARGET_DIR, base)
                with open(out_path, "wb") as f:
                    f.write(zf.read(member))
                print(f"[ok] Extracted {base}")
            elif base in {f"{k}.Z" for k in EXPECTED_ROWS}:
                z_path = os.path.join(TARGET_DIR, base)
                with open(z_path, "wb") as f:
                    f.write(zf.read(member))
                target_name = base[:-2]
                out_path = os.path.join(TARGET_DIR, target_name)
                if _try_uncompress_z(z_path, out_path):
                    os.remove(z_path)
                    print(f"[ok] Decompressed {base} -> {target_name}")
                else:
                    print(f"[warn] Saved {base}, but no Unix .Z decompressor (gzip/7z) was found.")

    if check_existing():
        print(f"[ok] Verified ISOLET files in {TARGET_DIR}: {EXPECTED_ROWS}")
        return 0

    print("[error] Expected .data files were not fully unpacked.")
    print("        Please unpack isolet1+2+3+4.data and isolet5.data into:")
    print(f"        {TARGET_DIR}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
