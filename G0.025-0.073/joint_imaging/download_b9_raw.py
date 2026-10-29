#!/usr/bin/env python3
"""
Download the raw ASDMs and the auxiliary (calibration + script) package for the
two Band 9 member OUSs, which is what ``restore_member.py`` needs.

The Band 3 and Band 7 members already have ``raw/``, ``calibration/`` and
``script/`` on disk; only Band 9 was fetched product-only (see
``download_ous_Xa2f.py`` / ``download_ous_Xa31.py``).

Volumes:
    uid://A001/X3845/Xa2f (TM1)  2 ASDMs, 56.3 + 56.0 GB, auxiliary 1.39 GB
    uid://A001/X3845/Xa31 (TM2)  1 ASDM,  42.0 GB,         auxiliary 0.62 GB

Downloads land in the repository root (that is where the existing
``*.asdm.sdm.tar`` files live) and are untarred in place; ALMA tars carry the
full ``2025.1.00021.S/science_goal.../member.../raw/`` path inside, so untarring
from the root puts everything where the archive tree expects it.

Usage:
    python download_b9_raw.py --list        # show what would be fetched
    python download_b9_raw.py               # download + untar
    python download_b9_raw.py --no-untar    # download only
"""
import argparse
import os
import subprocess
import sys

import keyring
import numpy as np
from astroquery.alma import Alma

USERNAME = "keflavich"
OUS_IDS = ["uid://A001/X3845/Xa2f", "uid://A001/X3845/Xa31"]

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_alma():
    alma = Alma()
    alma.archive_url = "https://almascience.nrao.edu"
    password = keyring.get_password("almascience.nrao.edu", USERNAME)
    if password is None:
        alma.login(USERNAME)
    else:
        alma.login(USERNAME, store_password=False)
    return alma


def size_gb(row):
    cl = row["content_length"]
    return 0.0 if cl is np.ma.masked else float(cl) / 1e9


def wanted(fn):
    """Raw ASDMs and the auxiliary package (calibration tables + scriptForPI)."""
    return fn.endswith(".asdm.sdm.tar") or fn.endswith("_auxiliary.tar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list only, download nothing")
    ap.add_argument("--no-untar", action="store_true", help="download but do not untar")
    args = ap.parse_args()

    alma = get_alma()

    urls = []
    for ous in OUS_IDS:
        info = alma.get_data_info(ous, expand_tarfiles=False)
        print("== %s" % ous)
        for row in info:
            url = row["access_url"]
            if not url:
                continue
            fn = url.split("/")[-1]
            keep = wanted(fn)
            print("   %-6s %9.2f GB  %s" % ("take" if keep else "skip", size_gb(row), fn))
            if keep:
                urls.append(url)

    total = 0.0
    for ous in OUS_IDS:
        info = alma.get_data_info(ous, expand_tarfiles=False)
        for row in info:
            if row["access_url"] and wanted(row["access_url"].split("/")[-1]):
                total += size_gb(row)
    print("\n%d files, %.1f GB total" % (len(urls), total))

    if args.list:
        return 0

    print("Downloading into %s" % BASE)
    files = alma.download_files(urls, savedir=BASE, cache=True)

    if args.no_untar:
        print("Downloaded; skipping untar as requested.")
        for f in files:
            print("   ", f)
        return 0

    for f in files:
        if not str(f).endswith(".tar"):
            continue
        print("Untarring %s" % f)
        subprocess.check_call(["tar", "xf", str(f)], cwd=BASE)

    print("Done.  Verify with:")
    print("   ls %s/2025.1.00021.S/science_goal.uid___A001_X3845_Xa2d/group.*/member.*/{raw,calibration,script}"
          % BASE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
