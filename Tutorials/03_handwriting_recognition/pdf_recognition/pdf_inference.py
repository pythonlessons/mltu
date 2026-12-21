"""Recognise handwritten text in scanned PDF documents (or page images).

Each page is rendered to a grey image, segmented into lines and words (segmentation.py),
and every word is read by the CRNN word recogniser (recognizer.py). Words are joined by
spaces and lines by line breaks. The model reads English handwriting of the kind in IAM;
printed text, tables and other languages are outside what it was trained on.

  python pdf_inference.py --model Models/pdf_htr scan.pdf --out results/
  python pdf_inference.py --model Models/pdf_htr page.png --rule-band --overlay

For every input it writes <name>.txt (recognised text, pages separated by form feeds),
<name>.json (boxes, words, confidences per page) and, with --overlay, one PNG per page with
the word boxes drawn on it.
"""
import argparse
import json
import os
import sys
import time
import typing

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling modules, also with PYTHONSAFEPATH

from recognizer import WordRecognizer
from segmentation import SegmenterConfig, segment


def pdf_pages(path: str, dpi: int = 300) -> typing.Iterator[np.ndarray]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    try:
        for i in range(len(pdf)):
            img = pdf[i].render(scale=dpi / 72, grayscale=True).to_numpy()
            yield img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    finally:
        pdf.close()


def load_pages(path: str, dpi: int = 300) -> typing.Iterator[np.ndarray]:
    if path.lower().endswith(".pdf"):
        yield from pdf_pages(path, dpi)
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read {path}")
        yield img


def recognize_page(gray: np.ndarray, rec: WordRecognizer, cfg: SegmenterConfig) -> dict:
    words = segment(gray, cfg)
    results = rec([w.image for w in words]) if words else []
    lines: typing.Dict[int, list] = {}
    for w, (text, conf) in zip(words, results):
        lines.setdefault(w.line, []).append(dict(text=text, confidence=round(conf, 4), box=list(w.box)))
    ordered = [sorted(v, key=lambda d: d["box"][0]) for _, v in sorted(lines.items())]
    text = "\n".join(" ".join(d["text"] for d in line if d["text"]) for line in ordered)
    return dict(text=text, lines=ordered, size=[int(gray.shape[1]), int(gray.shape[0])])


def draw(gray: np.ndarray, page: dict) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for li, line in enumerate(page["lines"]):
        colour = (0, 0, 255) if li % 2 == 0 else (255, 0, 0)
        for d in line:
            x0, y0, x1, y1 = d["box"]
            cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
            cv2.putText(img, d["text"], (x0, max(15, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="PDF files or page images")
    p.add_argument("--model", required=True, help="folder written by export_onnx.py")
    p.add_argument("--out", default="pdf_results")
    p.add_argument("--dpi", type=int, default=300, help="rendering resolution for PDF pages")
    p.add_argument("--rule-band", action="store_true", help="keep only the ruled band with most ink (IAM-style forms)")
    p.add_argument("--gap-factor", type=float, default=SegmenterConfig.gap_factor)
    p.add_argument("--no-deskew", dest="deskew", action="store_false", help="do not straighten rotated pages")
    p.add_argument("--adaptive-gaps", action="store_true", help="choose the word gap per line (Otsu)")
    p.add_argument("--gap-min", type=float, default=SegmenterConfig.gap_min)
    p.add_argument("--gap-max", type=float, default=SegmenterConfig.gap_max)
    p.add_argument("--overlay", action="store_true", help="also save pages with word boxes drawn")
    a = p.parse_args()

    rec = WordRecognizer(a.model)
    cfg = SegmenterConfig(rule_band=a.rule_band, gap_factor=a.gap_factor, adaptive_gaps=a.adaptive_gaps,
                          gap_min=a.gap_min, gap_max=a.gap_max, deskew=a.deskew)
    os.makedirs(a.out, exist_ok=True)
    for path in a.inputs:
        name = os.path.splitext(os.path.basename(path))[0]
        pages, t = [], time.time()
        for i, gray in enumerate(load_pages(path, a.dpi)):
            page = recognize_page(gray, rec, cfg)
            pages.append(page)
            if a.overlay:
                cv2.imwrite(os.path.join(a.out, f"{name}_page{i + 1}.png"), draw(gray, page))
        with open(os.path.join(a.out, name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n\f".join(pg["text"] for pg in pages) + "\n")
        with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(source=os.path.basename(path), pages=pages), f, ensure_ascii=False, indent=1)
        n = sum(len(l) for pg in pages for l in pg["lines"])
        print(f"{path}: {len(pages)} page(s), {n} words, {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
