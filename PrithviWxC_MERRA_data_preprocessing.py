"""Preprocess raw MERRA-2 into Prithvi WxC daily files.

Example:
    python PrithviWxC_MERRA_data_preprocessing.py --raw-dir /path/raw --out-dir /path/out \
        --start 20200101 --end 20200105
"""

import argparse
import logging

import numpy as np

from prithviwxc_src import process_day

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True, help="Directory (searched recursively) with raw MERRA-2 .nc4 files")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--start", required=True, help="First date, YYYYMMDD")
    p.add_argument("--end", help="Last date, YYYYMMDD (default: --start)")
    p.add_argument("--only", choices=["sfc", "pres"], help="Write only one of the two files")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    def as_day(s):
        return np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}")

    for d in np.arange(as_day(a.start), as_day(a.end or a.start) + 1):
        date_str = str(d).replace("-", "")
        logging.info("processing %s", date_str)
        process_day(date_str, a.raw_dir, a.out_dir, sfc=a.only != "pres", pres=a.only != "sfc")
