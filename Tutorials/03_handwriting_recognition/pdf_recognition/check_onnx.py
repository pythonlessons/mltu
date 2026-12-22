"""Check that the exported ONNX model gives the same output as the Keras model it came from.

Word images are cut from IAM form scans with IAM's own word boxes, so no test data
beyond the forms is needed:

  python check_onnx.py --weights best-213.npz --model Models/pdf_htr --forms DIR --ascii ascii/ --limit 20

Prints the largest difference between the two models' output probabilities and the share of
words for which the greedy decodings are identical.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))                                 # ../model.py
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../..")))       # repository root (mltu)

from recognizer import WordRecognizer  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="best-<epoch>.npz or model.h5 used for the export")
    p.add_argument("--model", required=True, help="folder written by export_onnx.py")
    p.add_argument("--forms", required=True, help="folder with IAM form images")
    p.add_argument("--ascii", required=True, help="folder with words.txt")
    p.add_argument("--limit", type=int, default=20, help="number of forms to use")
    a = p.parse_args()

    rec = WordRecognizer(a.model)
    words = {}
    for l in open(os.path.join(a.ascii, "words.txt"), encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        s = l.rstrip("\n").split(" ")
        if s[1] == "ok" and int(s[3]) >= 0:
            x, y, w, h = map(int, s[3:7])
            words[s[0]] = (x, y, x + w, y + h)
    paths = sorted(glob.glob(os.path.join(a.forms, "**", "*.png"), recursive=True))[:a.limit]
    crops = []
    for path in paths:
        form = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        crops += [img[y0:y1, x0:x1] for wid, (x0, y0, x1, y1) in words.items()
                  if wid.startswith(form + "-") and y1 > y0 and x1 > x0]
    x = np.stack([rec.preprocess(c) for c in crops]).astype(np.float32)

    import keras  # noqa: F401
    from model import train_model
    model = train_model((rec.height, rec.width, 3), len(rec.vocab))
    if a.weights.endswith(".npz"):
        with np.load(a.weights) as z:
            model.set_weights([z[k] for k in z.files])
    else:
        model.load_weights(a.weights)
    k_out = np.concatenate([model.predict(x[i:i + 256], verbose=0) for i in range(0, len(x), 256)])
    o_out = np.concatenate([rec.session.run(None, {rec.input_name: x[i:i + 256]})[0] for i in range(0, len(x), 256)])
    same = sum(rec.decode(k)[0] == rec.decode(o)[0] for k, o in zip(k_out, o_out))
    print(f"{len(paths)} forms, {len(crops)} word images")
    print(f"largest absolute difference of output probabilities: {np.abs(k_out - o_out).max():.2e}")
    print(f"identical greedy decodings: {same} of {len(crops)} ({100 * same / len(crops):.2f}%)")


if __name__ == "__main__":
    main()
