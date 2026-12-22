"""Evaluate the PDF pipeline on whole IAM form pages.

Each selected form scan is saved as a one-page PDF (300 dpi) and passed through the same
code as pdf_inference.py. The recognised page text is compared with the IAM transcription
of the handwritten part (lines.txt). Three groups of numbers are reported:

  page   CER and WER of the whole page text (Eqs. 1 and 2 summed over all pages), after
         normalising white space and attaching punctuation to the preceding word in both
         reference and output, since IAM separates punctuation marks as words.
  boxes  word detection precision and recall: a detected box matches an IAM word box
         (words.txt) when their intersection over union is at least 0.5.
  oracle word CER and WER when the same model reads the IAM word boxes cut from the same
         pages, i.e. with perfect segmentation. The gap to "page" is the cost of segmentation.

Forms are selected by the official writer-independent partition: a form belongs to a set
when all its lines are listed in that set's file. Tune on --subset train, report --subset test.

  python evaluate_iam_forms.py --forms DIR --ascii DIR --partition DIR --model Models/pdf_htr \
                               --subset test --out eval_test
"""
import argparse
import csv
import glob
import json
import os
import sys
import re
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling modules, also with PYTHONSAFEPATH

from pdf_inference import load_pages, recognize_page
from recognizer import WordRecognizer
from segmentation import SegmenterConfig, segment

PUNCT = re.compile(r"\s+([.,;:!?)\]}]|'(?:s|t|d|ll|re|ve|m)\b)")


def normalise(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return PUNCT.sub(r"\1", text)


def edits(a, b) -> int:
    """Levenshtein distance between two sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


LINE_BOXES = {}     # IAM line id -> (x0, y0, x1, y1) in scan pixels, filled by read_iam


def read_iam(ascii_dir: str):
    lines, words = {}, {}
    LINE_BOXES.clear()
    for l in open(os.path.join(ascii_dir, "lines.txt"), encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        s = l.rstrip("\n").split(" ")
        lines[s[0]] = s[-1].replace("|", " ")
        x, y, w, h = map(int, s[4:8])
        LINE_BOXES[s[0]] = (x, y, x + w, y + h)
    for l in open(os.path.join(ascii_dir, "words.txt"), encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        s = l.rstrip("\n").split(" ")
        x, y, w, h = map(int, s[3:7])
        words[s[0]] = dict(seg=s[1], box=(x, y, x + w, y + h), text=s[-1])
    return lines, words


def select_forms(lines: dict, partition_dir: str, subset: str):
    files = {"train": ["trainset.txt"], "val": ["validationset1.txt", "validationset2.txt"], "test": ["testset.txt"]}[subset]
    chosen = set()
    for f in files:
        chosen |= {l.strip() for l in open(os.path.join(partition_dir, f)) if l.strip()}
    by_form = {}
    for lid in lines:
        by_form.setdefault("-".join(lid.split("-")[:2]), []).append(lid)
    return sorted(f for f, ls in by_form.items() if all(l in chosen for l in ls))


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(pred, gold, thr=0.5) -> int:
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, n = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); n += 1
    return n


def degrade(img: np.ndarray, kind: str, value: float, seed: int):
    """Simulated scanning conditions, applied to the 300-dpi form scan before it becomes a PDF.
      rotate      page rotated by +-value degrees (sign chosen per form)
      noise       Gaussian noise with standard deviation `value` grey levels
      background  uneven illumination: brightness falls linearly to `value` (0-1) across the page
      blur        Gaussian blur with sigma `value` pixels
    Resolution and JPEG compression are set with --pdf-dpi and --jpeg-quality instead.
    Returns the degraded image and the rotation applied, in degrees (0 unless kind is rotate)."""
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32)
    a = 0.0
    if kind == "rotate":
        h, w = img.shape
        a = value * (1 if rng.random() < 0.5 else -1)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    elif kind == "noise":
        out = out + rng.normal(0, value, out.shape)
    elif kind == "background":
        h, w = img.shape
        yy, xx = np.mgrid[0:h, 0:w]
        out = out * (1 - (1 - value) * (xx / w + yy / h) / 2)
    elif kind == "blur":
        out = cv2.GaussianBlur(out, (0, 0), value)
    elif kind != "none":
        raise ValueError(f"unknown degradation {kind}")
    return np.clip(out, 0, 255).astype(np.uint8), a


def make_pdf(img: np.ndarray, path: str, dpi: int, quality: int) -> None:
    """One-page PDF holding the image as a JPEG at `dpi` (downsampled from 300 dpi)."""
    from PIL import Image
    if dpi != 300:
        img = cv2.resize(img, None, fx=dpi / 300, fy=dpi / 300, interpolation=cv2.INTER_AREA)
    Image.fromarray(img).save(path, resolution=dpi, quality=quality)


def page_from_lines(gray, boxes, rec, cfg):
    """Recognise a page whose text lines are given as boxes (render pixels): words are segmented and read
    inside each box, and the lines are kept in the given order."""
    lcfg = SegmenterConfig(**{**cfg.__dict__, "rule_band": False, "deskew": False})
    out, t_seg, t_rec = [], 0.0, 0.0
    h, w = gray.shape
    for (x0, y0, x1, y1) in boxes:
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crop = gray[y0:y1, x0:x1]
        # the segmenter drops components that touch the image border or are taller than a quarter of the
        # image (page-scale rules), so the line is placed on a white canvas with room around it
        ch, cw = crop.shape; my, mx = 3 * ch, ch
        canvas = np.full((ch + 2 * my, cw + 2 * mx), 255, dtype=gray.dtype); canvas[my:my + ch, mx:mx + cw] = crop
        t = time.time(); ws = segment(canvas, lcfg); t_seg += time.time() - t
        t = time.time(); res = rec([v.image for v in ws]) if ws else []; t_rec += time.time() - t
        ox, oy = x0 - mx, y0 - my
        line = sorted(([v.line, v.box[0], txt, (v.box[0] + ox, v.box[1] + oy, v.box[2] + ox, v.box[3] + oy)]
                       for v, (txt, _) in zip(ws, res)), key=lambda q: (q[0], q[1]))
        out.append([dict(text=q[2], box=list(q[3])) for q in line])
    text = "\n".join(" ".join(d["text"] for d in l if d["text"]) for l in out)
    return dict(text=text, lines=out), t_seg, t_rec


def segmented_page(gray, rec, cfg):
    """recognize_page with the segmentation and recognition times measured separately."""
    t = time.time(); ws = segment(gray, cfg); t_seg = time.time() - t
    t = time.time(); res = rec([v.image for v in ws]) if ws else []; t_rec = time.time() - t
    lines_ = {}
    for v, (txt, conf) in zip(ws, res):
        lines_.setdefault(v.line, []).append(dict(text=txt, box=list(v.box)))
    ordered = [sorted(l, key=lambda d: d["box"][0]) for _, l in sorted(lines_.items())]
    text = "\n".join(" ".join(d["text"] for d in l if d["text"]) for l in ordered)
    return dict(text=text, lines=ordered), t_seg, t_rec


def line_scores(form, lines, page_words):
    """Line-level CER: each detected word goes to the IAM line whose box overlaps its vertical extent most;
    a line's output is its words from left to right. Returns edits, reference characters, missed lines, lines,
    and words that fell on no IAM line."""
    ids = sorted(l for l in lines if l.startswith(form + "-"))
    got = {l: [] for l in ids}; stray = 0
    for (x0, y0, x1, y1), txt in page_words:
        best, ov = None, 0
        for l in ids:
            b = LINE_BOXES[l]
            o = min(y1, b[3]) - max(y0, b[1])
            if o > ov and min(x1, b[2]) > max(x0, b[0]):
                best, ov = l, o
        if best is None:
            stray += 1
        else:
            got[best].append((x0, txt))
    ce = cn = missed = 0
    for l in ids:
        ref = normalise(lines[l]); hyp = normalise(" ".join(t for _, t in sorted(got[l])))
        ce += edits(ref, hyp); cn += len(ref); missed += not got[l]
    return ce, cn, missed, len(ids), stray


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--forms", required=True, help="folder holding the IAM form images (any depth)")
    p.add_argument("--ascii", required=True, help="folder with lines.txt and words.txt")
    p.add_argument("--partition", required=True, help="folder with trainset.txt, ..., testset.txt")
    p.add_argument("--model", required=True)
    p.add_argument("--subset", default="test", choices=["train", "val", "test"])
    p.add_argument("--limit", type=int, default=0, help="use only the first N forms (0 = all)")
    p.add_argument("--gap-factor", type=float, default=SegmenterConfig.gap_factor)
    p.add_argument("--no-deskew", dest="deskew", action="store_false", help="do not straighten rotated pages")
    p.add_argument("--adaptive-gaps", action="store_true", help="choose the word gap per line (Otsu)")
    p.add_argument("--gap-min", type=float, default=SegmenterConfig.gap_min)
    p.add_argument("--gap-max", type=float, default=SegmenterConfig.gap_max)
    p.add_argument("--out", default="eval_forms")
    p.add_argument("--pdf-dpi", type=int, default=300, help="resolution of the image stored in the PDF")
    p.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality of the image stored in the PDF")
    p.add_argument("--seed-offset", type=int, default=0, help="another random draw of the degradation (0 = the reported one)")
    p.add_argument("--max-skew", type=float, default=SegmenterConfig.max_skew, help="largest rotation searched by deskewing, degrees")
    p.add_argument("--degrade", default="none", help="KIND=VALUE: rotate=2, noise=15, background=0.6, blur=1.5")
    p.add_argument("--scanned", help="real scans instead of simulated PDFs: a folder of <form id>.pdf files, "
                                     "or one multi-page PDF together with --order")
    p.add_argument("--line-source", default="segment",
                   help="where text lines come from: segment (the pipeline), iam (IAM's line boxes), or a folder of "
                        "<form>.json files with a 'lines' list of [x0, y0, x1, y1] boxes in pixels of the 300-dpi render")
    p.add_argument("--order", help="text file with one form id per page of the --scanned PDF")
    a = p.parse_args()

    lines, words = read_iam(a.ascii)
    forms = select_forms(lines, a.partition, a.subset)
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(a.forms, "**", "*.png"), recursive=True)}
    missing = [f for f in forms if f not in paths]
    forms = [f for f in forms if f in paths]
    scanned = {}
    if a.scanned:                                  # form id -> (pdf path, page index)
        if os.path.isdir(a.scanned):
            for f in glob.glob(os.path.join(a.scanned, "*.pdf")):
                scanned[os.path.splitext(os.path.basename(f))[0]] = (f, 0)
        else:
            if not a.order:
                p.error("--scanned with a single PDF needs --order")
            ids = [l.strip() for l in open(a.order) if l.strip()]
            scanned = {fid: (a.scanned, i) for i, fid in enumerate(ids)}
        forms = [f for f in forms if f in scanned]
    if a.limit:
        forms = forms[:a.limit]
    print(f"{a.subset}: {len(forms)} forms with images ({len(missing)} listed forms have no image)")

    kind, _, v = a.degrade.partition("=")
    value = float(v) if v else 0.0
    geometry_kept = not a.scanned      # box metrics need the page geometry of the IAM boxes (rotated with the page)
    rec = WordRecognizer(a.model)
    cfg = SegmenterConfig(rule_band=True, gap_factor=a.gap_factor, adaptive_gaps=a.adaptive_gaps,
                          gap_min=a.gap_min, gap_max=a.gap_max, deskew=a.deskew, max_skew=a.max_skew)
    os.makedirs(a.out, exist_ok=True)
    tot = dict(ce=0, cn=0, we=0, wn=0, oce=0, ocn=0, owe=0, own=0, tp=0, np=0, ng=0, lce=0, lcn=0, miss=0, nl=0, stray=0)
    rows, t0 = [], time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for k, form in enumerate(forms):
            scan = cv2.imread(paths[form], cv2.IMREAD_GRAYSCALE)
            angle, t_page = 0.0, time.time()
            if a.scanned:                          # a real scan: page geometry differs from IAM's
                path, idx = scanned[form]
                gray = next(g for i, g in enumerate(load_pages(path, 300)) if i == idx)
            else:
                pdf = os.path.join(tmp, form + ".pdf")
                img, angle = degrade(scan, kind, value, seed=k + 1000 * a.seed_offset)
                make_pdf(img, pdf, a.pdf_dpi, a.jpeg_quality)
                t_page = time.time()
                gray = next(load_pages(pdf, 300))
            t_render = time.time() - t_page
            sy, sx = scan.shape[0] / gray.shape[0], scan.shape[1] / gray.shape[1]   # PDF render -> scan pixels

            if a.line_source == "segment":
                page, t_seg, t_rec = segmented_page(gray, rec, cfg)
            elif a.line_source == "iam":
                lb = [LINE_BOXES[l] for l in sorted(lines) if l.startswith(form + "-")]
                page, t_seg, t_rec = page_from_lines(gray, [(x0 / sx, y0 / sy, x1 / sx, y1 / sy) for x0, y0, x1, y1 in lb], rec, cfg)
            else:
                with open(os.path.join(a.line_source, form + ".json"), encoding="utf-8") as f:
                    lb = json.load(f)["lines"]
                page, t_seg, t_rec = page_from_lines(gray, lb, rec, cfg)
            t_page = time.time() - t_page
            ref = normalise("\n".join(lines[l] for l in sorted(lines) if l.startswith(form + "-")))
            hyp = normalise(page["text"])
            ce, we = edits(ref, hyp), edits(ref.split(), hyp.split())

            gold = [w for wid, w in words.items() if wid.startswith(form + "-") and w["box"][2] > w["box"][0] >= 0]
            pred = [(int(d["box"][0] * sx), int(d["box"][1] * sy), int(d["box"][2] * sx), int(d["box"][3] * sy))
                    for line in page["lines"] for d in line]
            gboxes = [w["box"] for w in gold]
            if not a.scanned and angle:              # IAM boxes follow the rotated page: bounding box of the rotated corners
                h, w_ = scan.shape
                m = cv2.getRotationMatrix2D((w_ / 2, h / 2), angle, 1.0)
                rb = []
                for (x0, y0, x1, y1) in gboxes:
                    c = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ m.T
                    rb.append((int(c[:, 0].min()), int(c[:, 1].min()), int(c[:, 0].max()), int(c[:, 1].max())))
                gboxes = rb
            tp = match(pred, gboxes) if geometry_kept else 0
            if geometry_kept and not angle:
                lce, lcn, miss, nl, stray = line_scores(form, lines, [(b, d["text"]) for b, d in
                                                                     zip(pred, [d for line in page["lines"] for d in line])])
            else:
                lce = lcn = miss = nl = stray = 0

            ok = [w for w in gold if w["seg"] == "ok" and w["text"]]          # oracle: IAM's own word boxes
            crops = [scan[y0:y1, x0:x1] for (x0, y0, x1, y1) in (w["box"] for w in ok)]
            outs = rec(crops) if crops else []
            oce = sum(edits(w["text"], o[0]) for w, o in zip(ok, outs))
            ocn = sum(len(w["text"]) for w in ok)
            owe = sum(w["text"] != o[0] for w, o in zip(ok, outs))

            for key, v in dict(ce=ce, cn=len(ref), we=we, wn=len(ref.split()), oce=oce, ocn=ocn, owe=owe,
                               own=len(ok), tp=tp, np=len(pred), ng=len(gold), lce=lce, lcn=lcn, miss=miss, nl=nl,
                               stray=stray).items():
                tot[key] += v
            rows.append(dict(form=form, ref_chars=len(ref), cer=round(100 * ce / max(1, len(ref)), 2),
                             wer=round(100 * we / max(1, len(ref.split())), 2), detected=len(pred), gold=len(gold),
                             matched=tp, oracle_cer=round(100 * oce / max(1, ocn), 2),
                             char_edits=ce, words=len(ref.split()), word_edits=we, seconds=round(t_page, 3),
                             render_s=round(t_render, 3), segment_s=round(t_seg, 3), recognise_s=round(t_rec, 3),
                             line_edits=lce, line_chars=lcn, missed_lines=miss, lines=nl, stray_words=stray))
            with open(os.path.join(a.out, form + ".json"), "w", encoding="utf-8") as f:
                json.dump(dict(form=form, size=[int(gray.shape[1]), int(gray.shape[0])], lines=page["lines"]), f)
            with open(os.path.join(a.out, form + ".txt"), "w", encoding="utf-8") as f:
                f.write("REFERENCE\n" + ref + "\n\nRECOGNISED\n" + hyp + "\n")
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(forms)} forms, {time.time() - t0:.0f} s", flush=True)

    summary = dict(
        subset=a.subset, forms=len(forms), gap_factor=a.gap_factor, adaptive_gaps=a.adaptive_gaps,
        gap_min=a.gap_min, gap_max=a.gap_max,
        page_cer=100 * tot["ce"] / tot["cn"], page_wer=100 * tot["we"] / tot["wn"],
        oracle_cer=100 * tot["oce"] / tot["ocn"], oracle_wer=100 * tot["owe"] / tot["own"],
        box_precision=100 * tot["tp"] / max(1, tot["np"]) if geometry_kept else None,
        box_recall=100 * tot["tp"] / max(1, tot["ng"]) if geometry_kept else None,
        degrade=a.degrade, scanned=bool(a.scanned), pdf_dpi=a.pdf_dpi, jpeg_quality=a.jpeg_quality, deskew=a.deskew,
        reference_chars=tot["cn"], reference_words=tot["wn"], seconds=round(time.time() - t0, 1),
        median_page_seconds=float(np.median([r["seconds"] for r in rows])), max_skew=a.max_skew, seed_offset=a.seed_offset,
        mean_page_seconds=float(np.mean([r["seconds"] for r in rows])),
        p95_page_seconds=float(np.percentile([r["seconds"] for r in rows], 95)),
        median_render_s=float(np.median([r["render_s"] for r in rows])),
        median_segment_s=float(np.median([r["segment_s"] for r in rows])),
        median_recognise_s=float(np.median([r["recognise_s"] for r in rows])),
        line_source=a.line_source,
        line_cer=100 * tot["lce"] / tot["lcn"] if tot["lcn"] else None,
        missed_lines=100 * tot["miss"] / tot["nl"] if tot["nl"] else None,
        stray_words=tot["stray"])
    with open(os.path.join(a.out, "pages.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary.items():
        print(f"{k:>16}: {v:.2f}" if isinstance(v, float) else f"{k:>16}: {v}")


if __name__ == "__main__":
    main()
