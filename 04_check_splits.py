"""Check whether versions of the same source photo appear in more than one split.

Roboflow names each exported file <source name>.rf.<hash>.jpg, so files with the same
source name were made from the same photo. Shared photos would make the scores look better
than they are (data leakage).
Example:  python 04_check_splits.py --root css-data
"""
import argparse
from itertools import combinations
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True, help="folder that contains train, valid and test")
root = Path(parser.parse_args().root)

sources = {}
for split in ("train", "valid", "test"):
    files = [p.name for p in (root / split / "images").iterdir() if p.is_file()]
    sources[split] = {name.split(".rf.")[0] for name in files}
    print(f"{split}: {len(files)} images from {len(sources[split])} source names")

for a, b in combinations(sources, 2):
    shared = sorted(sources[a] & sources[b])
    print(f"{a} and {b}: {len(shared)} shared source names", shared[:5])
