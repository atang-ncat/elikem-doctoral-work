"""Raw-pixel reference features (Paper 3, post hoc A3, design.md §9.1).

The M2 raw-pixel reference saved as an "encoder" so that the probe code can
use it: each cached slice z-scored within the head (pixels > 0) and
block-averaged to 56 x 56 (src/mechanism.py pixels()). Rows aligned with
data/inventory/images.csv.

Usage: python src/pixels56.py -> data/features/pixels_56.npy, pixels_56.json
"""

import hashlib
import json

import numpy as np

from data import load_index
from mechanism import pixels
from probes import FEATURES


def main():
    idx, meta = load_index()
    x = pixels(idx, meta).astype(np.float16)
    np.save(FEATURES / "pixels_56.npy", x)
    (FEATURES / "pixels_56.json").write_text(json.dumps({
        "encoder": "pixels_56", "source": "src/mechanism.py pixels(): z-scored within the head, 4x4 block mean",
        "n_images": len(x), "dim": x.shape[1], "dtype": "float16",
        "inventory_sha256": meta["inventory_sha256"],
        "features_sha256": hashlib.sha256((FEATURES / "pixels_56.npy").read_bytes()).hexdigest()}, indent=1) + "\n")
    print("pixels_56:", x.shape)


if __name__ == "__main__":
    main()
