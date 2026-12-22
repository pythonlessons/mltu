"""Text-line boxes from Kraken's learned baseline segmenter, for evaluate_iam_forms.py --line-source.

Uses the segmentation model that ships with Kraken (blla.mlmodel); no recognition model is needed.
For each form image, writes <form>.json with a 'lines' list of [x0, y0, x1, y1] boxes (bounding boxes of
Kraken's line polygons), ordered by rows (see rows_in_order), keeping only lines whose centre lies in the ruled band that the
pipeline itself keeps (IAM's handwriting area).

  python kraken_lines.py --forms DIR --out kraken_lines/ [--part 0 --parts 2]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from segmentation import binarize, rule_band_bounds  # noqa: E402


def rows_in_order(boxes):
    """Kraken may return a text line in several pieces. Pieces that overlap vertically by more than half the
    smaller height form one row; rows are read top to bottom and pieces left to right."""
    rows = []
    for b in sorted(boxes, key=lambda q: (q[1] + q[3]) / 2):
        for r in rows:
            top, bot = min(q[1] for q in r), max(q[3] for q in r)
            ov = min(bot, b[3]) - max(top, b[1])
            if ov > 0.5 * min(bot - top, b[3] - b[1]):
                r.append(b); break
        else:
            rows.append([b])
    rows.sort(key=lambda r: min(q[1] for q in r))
    return [q for r in rows for q in sorted(r, key=lambda q: q[0])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forms", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--list", help="text file of form ids to process (default: all images in --forms)")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()

    from kraken import blla
    from kraken.lib import vgsl
    import kraken
    model = vgsl.TorchVGSLModel.load_model(os.path.join(os.path.dirname(kraken.__file__), "blla.mlmodel"))
    paths = sorted(glob.glob(os.path.join(a.forms, "**", "*.png"), recursive=True))
    if a.list:
        keep = {l.strip() for l in open(a.list) if l.strip()}
        paths = [q for q in paths if os.path.splitext(os.path.basename(q))[0] in keep]
    paths = paths[a.part::a.parts]
    os.makedirs(a.out, exist_ok=True)
    for k, path in enumerate(paths):
        form = os.path.splitext(os.path.basename(path))[0]
        dst = os.path.join(a.out, form + ".json")
        if os.path.exists(dst):
            continue
        t = time.time()
        im = Image.open(path).convert("L")
        seg = blla.segment(im, model=model)
        y0, y1 = rule_band_bounds(binarize(np.array(im)))
        boxes = []
        for line in seg.lines:
            poly = np.array(line.boundary if line.boundary else line.baseline, float)
            bx = [float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())]
            if y0 <= (bx[1] + bx[3]) / 2 <= y1:
                boxes.append(bx)
        boxes = rows_in_order(boxes)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(dict(form=form, lines=boxes, all_lines=len(seg.lines), seconds=round(time.time() - t, 2)), f)
        print(f"{k + 1}/{len(paths)} {form}: {len(boxes)} of {len(seg.lines)} lines, {time.time() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
