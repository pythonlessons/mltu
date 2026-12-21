"""Classical page segmentation into text lines and words (OpenCV only, no learned model).

Steps
  1. Binarisation: the background is estimated by a large morphological closing and divided
     out, then Otsu's threshold is applied; components smaller than `min_area` are removed.
  2. Region: optionally, the page is cut to the band between ruled lines that holds most ink
     (`rule_band`, for forms such as IAM's whose handwriting sits between two printed rules).
  3. Lines: ink components are grouped into lines from the horizontal projection profile of
     a horizontally smeared image; each component goes to the line band holding its centre.
  4. Words: within a line, components are merged into words wherever the horizontal gap
     between them is smaller than `gap_factor` times the line's median stroke height.
  5. Crops: each word is cut from the grey image with a small margin; pixels that belong to
     other words or lines are painted white.

All lengths are relative to the estimated text height, so the defaults do not depend on the
scan resolution. Parameters were tuned on IAM training forms only.
"""
import dataclasses
import typing

import cv2
import numpy as np


@dataclasses.dataclass
class Word:
    box: typing.Tuple[int, int, int, int]    # x0, y0, x1, y1 in page pixels
    line: int
    image: np.ndarray = dataclasses.field(repr=False, default=None)


@dataclasses.dataclass
class SegmenterConfig:
    min_area_frac: float = 0.01      # components smaller than this fraction of (text height)^2 are noise
    rule_band: bool = False          # cut to the ruled band with most ink (IAM-style forms)
    line_smear: float = 3.0          # horizontal smearing for line finding, in text heights
    line_min_gap: float = 0.35       # minimum distance between line centres, in text heights
    gap_factor: float = 0.40         # word gap threshold, in text heights (fixed, or fallback for short lines)
    adaptive_gaps: bool = False      # choose the word gap threshold per line from its gap distribution
    gap_min: float = 0.2             # bounds of the adaptive threshold, in text heights
    gap_max: float = 0.8
    margin: float = 0.12             # crop margin, in text heights
    deskew: bool = True              # rotate the page so that text lines are horizontal
    max_skew: float = 15.0           # largest rotation searched by deskewing, in degrees (5 in the first evaluation)
    mark_size: float = 0.45          # components smaller than this (both sides) are marks, in text heights
    small_word: float = 0.8          # words smaller than this (both sides) are treated as punctuation
    mark_reach: float = 0.8          # how far a mark may be from the word it is attached to


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255, background = 0."""
    k = max(15, (min(gray.shape) // 40) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    norm = cv2.divide(gray, background, scale=255)
    _, ink = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def text_height(ink: np.ndarray) -> float:
    """Typical height of the strokes that carry the ink: the area-weighted median height of
    connected components. Weighting by area keeps small fragments, dots and noise from
    dominating, so the estimate follows the size of the handwriting. All other lengths are
    multiples of it."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h, a = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    ok = (h > 3) & (h < ink.shape[0] / 4)
    if not ok.any():
        return 40.0
    order = np.argsort(h[ok])
    cum = np.cumsum(a[ok][order])
    return float(h[ok][order][np.searchsorted(cum, cum[-1] / 2)])


def rule_mask(ink: np.ndarray) -> np.ndarray:
    """Pixels of long horizontal printed lines (at least a third of the page width).
    Scanned rules are slightly slanted, so the image is first thickened vertically."""
    h, w = ink.shape
    thick = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, h // 700))))
    return cv2.morphologyEx(thick, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 3, 1)))


def find_rules(ink: np.ndarray) -> typing.List[int]:
    """Row of each long horizontal printed line."""
    rows = np.where(rule_mask(ink).sum(1) > 0)[0]
    if not len(rows):
        return []
    groups = np.split(rows, np.where(np.diff(rows) > 5)[0] + 1)
    return [int(g.mean()) for g in groups]


def rule_band_bounds(ink: np.ndarray) -> typing.Tuple[int, int]:
    rules = find_rules(ink)
    edges = [0] + rules + [ink.shape[0]]
    best, bounds = -1, (0, ink.shape[0])
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < ink.shape[0] * 0.1:
            continue
        mass = int(ink[a + 10:b - 10].sum()) if b - a > 20 else 0
        if mass > best:
            best, bounds = mass, (a + 10, b - 10)
    return bounds


def _line_bands(ink: np.ndarray, th: float, cfg: SegmenterConfig) -> typing.List[typing.Tuple[int, int, int]]:
    """Return (top, centre, bottom) of each text line."""
    smear = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(cfg.line_smear * th)), 1)))
    profile = smear.sum(1).astype(float) / 255
    k = max(3, int(th * 0.5)) | 1
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    if profile.max() <= 0:
        return []
    thr = 0.15 * np.percentile(profile[profile > 0], 90)
    # peaks: local maxima above thr at least line_min_gap * th apart (greedy, strongest first)
    min_d = max(3, int(cfg.line_min_gap * th * 2))
    order = np.argsort(-profile)
    peaks = []
    for i in order:
        if profile[i] < thr:
            break
        if all(abs(i - p) >= min_d for p in peaks):
            peaks.append(int(i))
    peaks.sort()
    bands = []
    for j, c in enumerate(peaks):
        top = 0 if j == 0 else peaks[j - 1] + int(np.argmin(profile[peaks[j - 1]:c + 1]))
        bot = ink.shape[0] if j == len(peaks) - 1 else c + int(np.argmin(profile[c:peaks[j + 1] + 1]))
        bands.append((top, c, bot))
    return bands


def estimate_skew(ink: np.ndarray, max_angle: float = 5.0, step: float = 0.25) -> float:
    """Angle in degrees that makes text lines horizontal: the rotation that maximises the
    variance of the horizontal projection profile (sharp peaks at lines, empty gaps between)."""
    scale = 800 / max(ink.shape)
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else ink
    h, w = small.shape
    best, best_a = -1.0, 0.0
    for a in np.arange(-max_angle, max_angle + 1e-9, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(small, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(r.sum(1, dtype=np.float64)))
        if v > best:
            best, best_a = v, float(a)
    return best_a


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def _line_gap_threshold(comps, stats, th: float, cfg: "SegmenterConfig") -> float:
    """Word gap threshold for one line. With adaptive gaps, the horizontal gaps between the
    line's components are split into within-word and between-word gaps by Otsu's criterion,
    and the result is kept within [gap_min, gap_max] text heights; otherwise gap_factor is used."""
    if not cfg.adaptive_gaps:
        return cfg.gap_factor * th
    gaps, right = [], stats[comps[0], 0] + stats[comps[0], 2]
    for c in comps[1:]:
        x = stats[c, 0]
        if x > right:
            gaps.append(x - right)
        right = max(right, x + stats[c, 2])
    if len(gaps) < 4:
        return cfg.gap_factor * th
    g = np.sort(np.asarray(gaps, float))
    best, thr = -1.0, cfg.gap_factor * th
    for i in range(1, len(g)):
        w0, w1 = i / len(g), 1 - i / len(g)
        between = w0 * w1 * (g[:i].mean() - g[i:].mean()) ** 2
        if between > best:
            best, thr = between, (g[i - 1] + g[i]) / 2
    return float(np.clip(thr, cfg.gap_min * th, cfg.gap_max * th))


def segment(gray: np.ndarray, cfg: SegmenterConfig = SegmenterConfig()) -> typing.List[Word]:
    """Words of a page. With cfg.deskew the page is first rotated so that lines are
    horizontal; word images come from the straightened page, and boxes are mapped back
    to the coordinates of the page as given."""
    ink = binarize(gray)
    back = None
    if cfg.deskew:
        angle = estimate_skew(ink, cfg.max_skew)
        if abs(angle) > 1e-6:
            h, w = gray.shape
            back = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0))
            gray = rotate(gray, angle)
            ink = binarize(gray)
    y_off = 0
    if cfg.rule_band:
        y0, y1 = rule_band_bounds(ink)
        ink, y_off = ink[y0:y1].copy(), y0
        ink[cv2.dilate(rule_mask(ink), np.ones((3, 3), np.uint8)) > 0] = 0
    th = text_height(ink)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    area, hgt, wid = stats[:, cv2.CC_STAT_AREA], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
    keep = np.zeros(n, bool)
    left = stats[:, cv2.CC_STAT_LEFT]
    at_edge = (left <= 1) | (left + wid >= ink.shape[1] - 1)          # scanner borders, page edges
    keep[1:] = ((area[1:] >= cfg.min_area_frac * th * th) & (hgt[1:] < min(6 * th, ink.shape[0] / 4))
                & (wid[1:] < 0.5 * ink.shape[1]) & ~at_edge[1:])
    # marks: dots, commas, full stops. They are attached to words afterwards instead of
    # shaping lines and words themselves.
    mark = keep & (hgt < cfg.mark_size * th) & (wid < cfg.mark_size * th)
    body = keep & ~mark
    clean = np.where(body[labels], 255, 0).astype(np.uint8)
    bands = _line_bands(clean, th, cfg)
    if not bands:
        return []
    tops = np.array([b[0] for b in bands])

    comp_line = np.full(n, -1)
    for c in np.where(body)[0]:
        comp_line[c] = int(np.searchsorted(tops, cents[c, 1], side="right") - 1)

    words: typing.List[Word] = []
    owner = np.full(n, -1)                      # component -> word index
    members: typing.List[list] = []
    for li in range(len(bands)):
        comps = [c for c in np.where(comp_line == li)[0]]
        if not comps:
            continue
        comps.sort(key=lambda c: stats[c, cv2.CC_STAT_LEFT])
        gap_thr = _line_gap_threshold(comps, stats, th, cfg)
        groups, cur, right = [], [comps[0]], stats[comps[0], 0] + stats[comps[0], 2]
        for c in comps[1:]:
            x = stats[c, cv2.CC_STAT_LEFT]
            if x - right > gap_thr:
                groups.append(cur); cur = []
            cur.append(c)
            right = max(right, x + stats[c, cv2.CC_STAT_WIDTH])
        groups.append(cur)
        for g in groups:
            for c in g:
                owner[c] = len(words)
            members.append(list(g))
            words.append(Word(box=(0, 0, 0, 0), line=li))

    def bbox(cs):
        return (min(stats[c, 0] for c in cs), min(stats[c, 1] for c in cs),
                max(stats[c, 0] + stats[c, 2] for c in cs), max(stats[c, 1] + stats[c, 3] for c in cs))

    boxes = [bbox(m) for m in members]
    for c in np.where(mark)[0]:                 # attach each mark to the nearest word
        cx, cy = cents[c]
        best, best_d = -1, np.inf
        for wi, (x0, y0, x1, y1) in enumerate(boxes):
            dx = max(x0 - cx, 0, cx - x1); dy = max(y0 - cy, 0, cy - y1)
            if dx <= cfg.mark_reach * th and dy <= cfg.mark_reach * th and dx + dy < best_d:
                best, best_d = wi, dx + dy
        if best >= 0:
            owner[c] = best; members[best].append(c)

    # punctuation-sized "words" (a comma that fell into the next line band, a stray mark):
    # join the nearest proper word within reach, otherwise drop them if their line has no other word
    boxes = [bbox(m) for m in members]
    small = [(b[2] - b[0]) < cfg.small_word * th and (b[3] - b[1]) < cfg.small_word * th for b in boxes]
    alive = [True] * len(members)
    for wi in [i for i, sm in enumerate(small) if sm]:
        x0, y0, x1, y1 = boxes[wi]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best, best_d = -1, np.inf
        for wj, (a0, b0, a1, b1) in enumerate(boxes):
            if wj == wi or small[wj] or not alive[wj]:
                continue
            dx = max(a0 - cx, 0, cx - a1); dy = max(b0 - cy, 0, cy - b1)
            if dx <= cfg.mark_reach * th and dy <= cfg.mark_reach * th and dx + dy < best_d:
                best, best_d = wj, dx + dy
        if best >= 0:
            members[best] += members[wi]; alive[wi] = False
            boxes[best] = bbox(members[best])
        elif sum(alive[k] and words[k].line == words[wi].line for k in range(len(words))) == 1:
            alive[wi] = False
    for wi, m in enumerate(members):
        if alive[wi]:
            for c in m:
                owner[c] = wi
        else:
            for c in m:
                owner[c] = -1
    for wi, m in enumerate(members):
        x0, y0, x1, y1 = bbox(m)
        words[wi].box = (int(x0), int(y0 + y_off), int(x1), int(y1 + y_off))
    keep_idx = [i for i, a in enumerate(alive) if a]
    remap = {old: new for new, old in enumerate(keep_idx)}
    owner = np.array([remap.get(o, -1) for o in owner])
    words = [words[i] for i in keep_idx]

    # crops from the grey page, other words' ink painted white
    m = int(cfg.margin * th)
    for wi, w in enumerate(words):
        x0, y0, x1, y1 = w.box
        X0, Y0 = max(0, x0 - m), max(0, y0 - m)
        X1, Y1 = min(gray.shape[1], x1 + m), min(gray.shape[0], y1 + m)
        crop = gray[Y0:Y1, X0:X1].copy()
        lab = labels[Y0 - y_off:Y1 - y_off, X0:X1] if Y1 - y_off <= labels.shape[0] and Y0 >= y_off else None
        if lab is not None and lab.shape == crop.shape:
            foreign = (lab > 0) & (owner[lab] >= 0) & (owner[lab] != wi)   # only ink of other words
            foreign = cv2.dilate(foreign.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            crop[foreign] = 255
        w.image = crop
    if back is not None:                         # boxes in the coordinates of the input page
        for w in words:
            x0, y0, x1, y1 = w.box
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ back.T
            w.box = (int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()))
    return words
