"""Off-the-shelf baseline for the page-level evaluation: Tesseract OCR on the same IAM form pages.

Each form is stored as a one-page PDF and rendered at 300 dpi exactly as in evaluate_iam_forms.py. Tesseract
reads the same ruled band that the pipeline keeps (IAM's handwriting area), as one block of text (--psm 6)
with its English LSTM model. Page CER and WER are computed as in evaluate_iam_forms.py.

  python tesseract_baseline.py --forms DIR --ascii ascii/ --partition PART/ --out tesseract_test/
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_iam_forms import edits, make_pdf, normalise, read_iam, select_forms  # noqa: E402
from pdf_inference import load_pages  # noqa: E402
from segmentation import binarize, rule_band_bounds  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forms", required=True)
    p.add_argument("--ascii", required=True)
    p.add_argument("--partition", required=True)
    p.add_argument("--subset", default="test", choices=["train", "val", "test"])
    p.add_argument("--psm", default="6")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    version = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    lines, _ = read_iam(a.ascii)
    forms = select_forms(lines, a.partition, a.subset)
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(a.forms, "**", "*.png"), recursive=True)}
    forms = [f for f in forms if f in paths]
    os.makedirs(a.out, exist_ok=True)
    rows, tot, t0 = [], dict(ce=0, cn=0, we=0, wn=0), time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for form in forms:
            pdf = os.path.join(tmp, form + ".pdf")
            make_pdf(cv2.imread(paths[form], cv2.IMREAD_GRAYSCALE), pdf, 300, 95)
            t = time.time()
            gray = next(load_pages(pdf, 300))
            y0, y1 = rule_band_bounds(binarize(gray))
            png = os.path.join(tmp, form + ".png")
            cv2.imwrite(png, gray[y0:y1])
            hyp = subprocess.run(["tesseract", png, "stdout", "-l", "eng", "--psm", a.psm],
                                 capture_output=True, text=True).stdout
            sec = time.time() - t
            ref = normalise("\n".join(lines[l] for l in sorted(lines) if l.startswith(form + "-")))
            hyp = normalise(hyp)
            ce, we = edits(ref, hyp), edits(ref.split(), hyp.split())
            for k, v in dict(ce=ce, cn=len(ref), we=we, wn=len(ref.split())).items():
                tot[k] += v
            rows.append(dict(form=form, ref_chars=len(ref), char_edits=ce, words=len(ref.split()), word_edits=we,
                             cer=round(100 * ce / max(1, len(ref)), 2), seconds=round(sec, 3)))
            with open(os.path.join(a.out, form + ".txt"), "w", encoding="utf-8") as f:
                f.write("REFERENCE\n" + ref + "\n\nRECOGNISED\n" + hyp + "\n")
    summary = dict(subset=a.subset, forms=len(forms), tesseract=version, psm=a.psm, language="eng",
                   page_cer=100 * tot["ce"] / tot["cn"], page_wer=100 * tot["we"] / tot["wn"],
                   seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "pages.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
