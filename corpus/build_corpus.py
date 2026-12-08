#!/usr/bin/env python3
"""Build a 32x32 white-on-black sketch corpus from the raw archives fetch.sh downloads.

    python -I build_corpus.py build --raw data/raw --out data/processed --sources emnist,hasy
    python -I build_corpus.py merge --processed data/processed --out data/corpus32

Conventions
  * ink is white (255), background is black (0), dtype uint8, shape [N, 32, 32]
  * raster sources: invert if needed, pad to square, one bicubic resize to 32x32
  * stroke sources: drawn on a 128px canvas, then one bicubic resize to 32x32

`build` writes <out>/<source>.npz (images, labels, classes), <out>/<source>.json
(provenance) and <out>/sheets/<source>.png (400 random samples for eyeballing).
"""
import argparse
import gzip
import io
import json
import os
import re
import struct
import subprocess
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

SIZE = 32
CANVAS = 128
NPROC = max(1, (os.cpu_count() or 4) - 2)
GLYPH_WIDTH = (1.3, 2.6)   # stroke width range, in final 32px pixels, for handwriting
DENSE_WIDTH = (1.0, 1.8)   # thinner range for many-stroke drawings (QuickDraw, CJK)


def seed_for(name):
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------- raster path

def fit32(im, margin=0.0):
    """White-on-black PIL 'L' image -> uint8 [32,32]: pad to square, bicubic resize.

    margin > 0 adds that fraction of black border per side first (for sources that
    ship glyphs cropped tight to the ink).
    """
    w, h = im.size
    if w != h or margin:
        s = int(round(max(w, h) / (1 - 2 * margin)))
        sq = Image.new("L", (s, s), 0)
        sq.paste(im, ((s - w) // 2, (s - h) // 2))
        im = sq
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def _resize_chunk(args):
    arr, invert = args
    out = np.empty((len(arr), SIZE, SIZE), np.uint8)
    for i, a in enumerate(arr):
        out[i] = fit32(Image.fromarray(255 - a if invert else a))
    return out


def resize_arrays(X, invert=False, chunk=4096):
    chunks = [(X[i:i + chunk], invert) for i in range(0, len(X), chunk)]
    with Pool(NPROC) as p:
        return np.concatenate(p.map(_resize_chunk, chunks))


def _decode(args):
    data, invert, margin = args
    im = Image.open(io.BytesIO(data)).convert("L")
    if invert:
        im = ImageOps.invert(im)
    return fit32(im, margin)


def decode_all(blobs, invert, margin=0.0):
    with Pool(NPROC) as p:
        return np.stack(p.map(_decode, [(b, invert, margin) for b in blobs], chunksize=512))


# ----------------------------------------------------------------- stroke path

def render(strokes, width=2.0, frame=None, margin=0.08):
    """List of [n,2] point arrays (y down) -> uint8 [32,32].

    frame=None fits the drawing's bounding box (aspect preserved) inside the margin.
    frame=(x0,y0,x1,y1) keeps the source's own coordinate box, so glyph proportions
    and position within the box survive.
    """
    scale = CANVAS / SIZE
    lw = max(1, int(round(width * scale)))
    if frame is None:
        pts = np.concatenate(strokes)
        lo, hi = pts.min(0), pts.max(0)
    else:
        lo, hi = np.array(frame[:2], float), np.array(frame[2:], float)
    span = float((hi - lo).max())
    box = CANVAS * (1 - 2 * margin) - (lw if frame is None else 0)
    sc = box / span if span > 1e-9 else 1.0
    off = (CANVAS - (hi - lo) * sc) / 2 - lo * sc
    im = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(im)
    r = lw / 2
    for s in strokes:
        p = np.asarray(s, float) * sc + off
        xy = [(float(x), float(y)) for x, y in p]
        if len(xy) > 1:
            d.line(xy, fill=255, width=lw, joint="curve")
        for x, y in (xy[0], xy[-1]):  # round caps; also makes single dots visible
            d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC), dtype=np.uint8)


def _render_job(args):
    strokes, seed, wrange = args
    rng = np.random.default_rng(seed)
    return render(strokes, width=rng.uniform(*wrange))


def render_all(stroke_lists, seed0, wrange=GLYPH_WIDTH):
    jobs = [(s, seed0 + i, wrange) for i, s in enumerate(stroke_lists)]
    with Pool(NPROC) as p:
        return np.stack(p.map(_render_job, jobs, chunksize=256))


def densify(s, step):
    """Resample a polyline so consecutive points are at most `step` apart."""
    s = np.asarray(s, float)
    if len(s) < 2:
        return s
    out = [s[:1]]
    for a, b in zip(s[:-1], s[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def jitter(strokes, rng, size):
    """Hand-drawn-style perturbation for clean vector glyphs in a size x size frame."""
    c = size / 2
    th = np.deg2rad(rng.normal(0, 4))
    sh = rng.normal(0, 0.08)
    sx, sy = rng.uniform(0.82, 1.0, 2)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = rot @ np.array([[1, sh], [0, 1]]) @ np.diag([sx, sy])
    t = rng.normal(0, 0.02, 2) * size
    out = []
    for s in strokes:
        u = np.linspace(0, 1, len(s))[:, None]
        p = s + rng.normal(0, 0.012 * size, 2)              # whole stroke slips
        for k in (1, 2):                                     # low-frequency wobble
            p = p + rng.normal(0, 0.008 * size / k, 2) * np.sin(np.pi * k * u + rng.uniform(0, 2 * np.pi))
        out.append((p - c) @ A.T + c + t)
    return out


def synth_variants(strokes, variants, seed, size, margin):
    """Variant 0 is the clean glyph; the rest are jittered. -> [variants,32,32]."""
    rng = np.random.default_rng(seed)
    frame = (0, 0, size, size)
    out = [render(strokes, width=1.4, frame=frame, margin=margin)]
    for _ in range(variants - 1):
        out.append(render(jitter(strokes, rng, size), width=rng.uniform(*DENSE_WIDTH), frame=frame, margin=margin))
    return np.stack(out)


def cap_per_class(labels, cap, rng):
    """Indices of a subsample keeping at most `cap` items per label."""
    labels = np.asarray(labels)
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def encode_labels(names):
    classes = sorted(set(names))
    lut = {c: i for i, c in enumerate(classes)}
    return np.array([lut[n] for n in names], np.int32), classes


# --------------------------------------------------------------------- sources
# Each returns (images uint8 [N,32,32], labels int32 [N], classes list[str], meta dict).

def src_emnist(raw, a):
    z = zipfile.ZipFile(raw / "emnist/gzip.zip")

    def idx(name):
        b = gzip.decompress(z.read(f"gzip/{name}"))
        magic, n = struct.unpack(">II", b[:8])
        if magic == 2051:
            r, c = struct.unpack(">II", b[8:16])
            return np.frombuffer(b, np.uint8, offset=16).reshape(n, r, c)
        return np.frombuffer(b, np.uint8, offset=8)

    X = np.concatenate([idx(f"emnist-byclass-{s}-images-idx3-ubyte.gz") for s in ("train", "test")])
    y = np.concatenate([idx(f"emnist-byclass-{s}-labels-idx1-ubyte.gz") for s in ("train", "test")])
    X = X.transpose(0, 2, 1)  # EMNIST ships images transposed
    mp = dict(l.split() for l in z.read("gzip/emnist-byclass-mapping.txt").decode().splitlines() if l.strip())
    classes = [chr(int(mp[str(i)])) for i in range(len(mp))]
    if a.limit:
        X, y = X[:a.limit], y[:a.limit]
    return resize_arrays(X), y.astype(np.int32), classes, dict(
        native="28x28 grayscale, white-on-black", conversion="ByClass train+test, un-transposed, bicubic 28->32",
        url="https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip", license="NIST public domain (unverified)")


def src_kannada(raw, a):
    parts = ["kannada_MNIST_train", "kannada_MNIST_test", "dig_MNIST"]
    X = np.concatenate([np.load(raw / f"kannada/X_{p}.npz")["arr_0"] for p in parts])
    y = np.concatenate([np.load(raw / f"kannada/y_{p}.npz")["arr_0"] for p in parts])
    if a.limit:
        X, y = X[:a.limit], y[:a.limit]
    return resize_arrays(X), y.astype(np.int32), [str(i) for i in range(10)], dict(
        native="28x28 grayscale, white-on-black", conversion="train+test+Dig-MNIST, bicubic 28->32",
        url="https://github.com/vinayprabhu/Kannada_MNIST", license="CC BY-SA 4.0 (unverified)")


def src_hasy(raw, a):
    blobs, rows = {}, None
    with tarfile.open(raw / "hasy/HASYv2.tar.bz2") as t:
        for m in t:
            if m.name.endswith(".png"):
                blobs[m.name] = t.extractfile(m).read()
            elif m.name == "hasy-data-labels.csv":
                rows = t.extractfile(m).read().decode().splitlines()[1:]
    paths, names = [], []
    for r in rows:
        path, _sid, rest = r.split(",", 2)
        latex = rest.rsplit(",", 1)[0]
        paths.append(path)
        names.append(latex)
    if a.limit:
        paths, names = paths[:a.limit], names[:a.limit]
    y, classes = encode_labels(names)
    return decode_all([blobs[p] for p in paths], invert=True), y, classes, dict(
        native="32x32 PNG, black-on-white", conversion="inverted, no resize needed",
        url="https://zenodo.org/records/259444", license="ODbL",
        notes="Derived from Detexify + write-math stroke data, so it overlaps the detexify source.")


def _zip_pngs(path, limit=0):
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
    if limit:
        names = names[:: max(1, len(names) // limit)][:limit]
    return z, names


def src_dhcd(raw, a):
    z, names = _zip_pngs(raw / "dhcd/dhcd.zip", a.limit)
    y, classes = encode_labels([n.split("/")[-2] for n in names])
    return decode_all([z.read(n) for n in names], invert=False), y, classes, dict(
        native="32x32 PNG, white-on-black", conversion="Train+Test, used as is",
        url="https://archive.ics.uci.edu/dataset/389", license="CC BY 4.0 (unverified)")


def src_ahcd(raw, a):
    letters = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
    blobs, names = [], []
    for part in ("train", "test"):
        z, ns = _zip_pngs(raw / f"ahcd/{part}.zip", a.limit)
        for n in ns:
            blobs.append(z.read(n))
            names.append(letters[int(re.search(r"label_(\d+)", n).group(1)) - 1])
    y, classes = encode_labels(names)
    return decode_all(blobs, invert=False), y, classes, dict(
        native="32x32 PNG, white-on-black", conversion="train+test, used as is",
        url="https://github.com/mloey/Arabic-Handwritten-Characters-Dataset", license="see repository (unverified)")


def src_banglalekha(raw, a):
    z, names = _zip_pngs(raw / "banglalekha/BanglaLekha-Isolated.zip", a.limit)
    y, classes = encode_labels([f"{int(n.split('/')[-2]):02d}" for n in names])
    return decode_all([z.read(n) for n in names], invert=False, margin=0.09), y, classes, dict(
        native="variable-size (~64-245px) PNG, white-on-black, cropped tight to the ink",
        conversion="pad to square with a 9% black margin per side, bicubic down to 32",
        url="https://data.mendeley.com/datasets/hf6sf8zrkc/2", license="CC BY 4.0 (unverified)")


def src_omniglot(raw, a):
    blobs, names = [], []
    for part in ("images_background", "images_evaluation"):
        z, ns = _zip_pngs(raw / f"omniglot/{part}.zip", a.limit)
        for n in ns:
            blobs.append(z.read(n))
            names.append("/".join(n.split("/")[1:3]))
    y, classes = encode_labels(names)
    return decode_all(blobs, invert=True), y, classes, dict(
        native="105x105 1-bit PNG, black-on-white", conversion="background+evaluation, inverted, bicubic 105->32",
        url="https://github.com/brendenlake/omniglot", license="MIT")


def _qd_job(args):
    path, n, seed = args
    rng = np.random.default_rng(seed)
    out = []
    with open(path, "rb") as f:
        for line in f:
            if len(out) >= n:
                break
            try:
                d = json.loads(line)
            except ValueError:  # the range download cuts the last line short
                continue
            if not d.get("recognized"):
                continue
            strokes = [np.stack([s[0], s[1]], 1).astype(float) for s in d["drawing"] if len(s[0])]
            if strokes:
                out.append(render(strokes, width=rng.uniform(*DENSE_WIDTH)))
    return np.stack(out) if out else np.zeros((0, SIZE, SIZE), np.uint8)


def src_quickdraw(raw, a):
    files = sorted((raw / "quickdraw/head").glob("*.ndjson"))
    if a.limit:
        files = files[:5]
    seed = seed_for("quickdraw")
    with Pool(NPROC) as p:
        res = p.map(_qd_job, [(str(f), a.quickdraw_per_class, seed + i) for i, f in enumerate(files)])
    y = np.concatenate([np.full(len(r), i, np.int32) for i, r in enumerate(res)])
    return np.concatenate(res), y, [f.stem for f in files], dict(
        native="vector strokes (simplified ndjson)",
        conversion=f"first {a.quickdraw_per_class} recognized drawings per category from the head of each file; "
                   f"bbox-fit, stroke width {DENSE_WIDTH}px, 128px canvas, bicubic to 32",
        url="https://github.com/googlecreativelab/quickdraw-dataset", license="CC BY 4.0",
        notes="Subsampled at download time (first 2 MB of each category), so not a uniform random sample.")


_PATH_D = re.compile(rb'<path[^>]*\sd="([^"]+)"')


def _kvg_job(args):
    svg, variants, seed = args
    from svg.path import parse_path
    strokes = []
    for m in _PATH_D.finditer(svg):
        pts = []
        for seg in parse_path(m.group(1).decode()):
            if type(seg).__name__ == "Move":
                continue
            for t in np.linspace(0, 1, 10):
                p = seg.point(t)
                pts.append((p.real, p.imag))
        if pts:
            strokes.append(np.array(pts))
    if not strokes:
        return np.zeros((0, SIZE, SIZE), np.uint8)
    return synth_variants(strokes, variants, seed, size=109, margin=0.0)


def src_kanjivg(raw, a):
    z = zipfile.ZipFile(raw / "kanjivg/kanjivg-main.zip")
    names = sorted(n for n in z.namelist() if re.fullmatch(r"kanji/[0-9a-f]{5}\.svg", n))
    if a.limit:
        names = names[:: max(1, len(names) // a.limit)][:a.limit]
    seed = seed_for("kanjivg")
    with Pool(NPROC) as p:
        res = p.map(_kvg_job, [(z.read(n), a.variants, seed + i) for i, n in enumerate(names)], chunksize=32)
    classes = [chr(int(Path(n).stem, 16)) for n in names]
    y = np.concatenate([np.full(len(r), i, np.int32) for i, r in enumerate(res)])
    return np.concatenate(res), y, classes, dict(
        native="stroke-centreline SVG, 109x109 box", synthetic=True,
        conversion=f"{a.variants} renders per glyph (1 clean + {a.variants - 1} jittered: affine, per-stroke slip, wobble, width)",
        url="https://github.com/KanjiVG/kanjivg/releases/tag/r20260714", license="CC BY-SA 3.0")


def _mmah_job(args):
    medians, variants, seed = args
    strokes = [densify(np.array(m, float) * [1, -1] + [0, 900], 20) for m in medians if len(m)]
    if not strokes:
        return np.zeros((0, SIZE, SIZE), np.uint8)
    return synth_variants(strokes, variants, seed, size=1024, margin=0.04)


def src_mmah(raw, a):
    rows = [json.loads(l) for l in open(raw / "mmah/graphics.txt", encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][:a.limit]
    seed = seed_for("mmah")
    with Pool(NPROC) as p:
        res = p.map(_mmah_job, [(r["medians"], a.variants, seed + i) for i, r in enumerate(rows)], chunksize=32)
    y = np.concatenate([np.full(len(r), i, np.int32) for i, r in enumerate(res)])
    return np.concatenate(res), y, [r["character"] for r in rows], dict(
        native="stroke median polylines, 1024x1024 box", synthetic=True,
        conversion=f"{a.variants} renders per glyph (1 clean + {a.variants - 1} jittered), medians drawn as strokes",
        url="https://github.com/skishore/makemeahanzi", license="Arphic Public License (unverified)")


_INK = "{http://www.w3.org/2003/InkML}"


def _crohme_job(data):
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []
    traces = {}
    for t in root.iter(_INK + "trace"):
        pts = []
        for tok in (t.text or "").split(","):
            v = tok.split()
            if len(v) >= 2:
                pts.append((float(v[0]), float(v[1])))
        if pts:
            traces[t.get("id")] = np.array(pts)
    out = []
    for g in root.iter(_INK + "traceGroup"):
        refs = [v.get("traceDataRef") for v in g.findall(_INK + "traceView")]
        ann = g.find(_INK + "annotation")
        label = (ann.text or "").strip() if ann is not None else ""
        strokes = [traces[r] for r in refs if r in traces]
        if label and strokes:
            out.append((label, strokes))
    return out


def src_crohme(raw, a):
    z = zipfile.ZipFile(raw / "crohme/CROHME_full_v2.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".inkml") and
                   (n.startswith("CROHME2013_data/TrainINKML/") or n.startswith("CROHME2013_data/TestINKMLGT/")))
    if a.limit:
        names = names[:a.limit]
    with Pool(NPROC) as p:
        res = p.map(_crohme_job, [z.read(n) for n in names], chunksize=64)
    syms = [s for r in res for s in r]
    total = len(syms)
    rng = np.random.default_rng(seed_for("crohme"))
    keep = cap_per_class([s[0] for s in syms], a.crohme_cap, rng)
    syms = [syms[i] for i in keep]
    y, classes = encode_labels([s[0] for s in syms])
    return render_all([s[1] for s in syms], seed_for("crohme")), y, classes, dict(
        native="online strokes (InkML expressions with per-symbol segmentation)",
        conversion=f"symbols cut out of CROHME 2013 train+test expressions ({total} total), "
                   f"capped at {a.crohme_cap} per class; bbox-fit, stroke width {GLYPH_WIDTH}px",
        url="http://www.iapr-tc11.org/dataset/CROHME/CROHME_full_v2.zip", license="CC BY-NC-SA 3.0 (unverified)")


def src_detexify(raw, a):
    names, strokes = [], []
    with gzip.open(raw / "detexify/detexify.sql.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("COPY samples"):
                break
        for line in f:
            if line.startswith("\\."):
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            try:
                js = json.loads(parts[2])
                ss = []
                for s in js:
                    pts = [(p["x"], p["y"]) if isinstance(p, dict) else (p[0], p[1]) for p in s]
                    if pts:
                        ss.append(np.array(pts, float))
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            if ss and np.isfinite(np.concatenate(ss)).all():
                names.append(parts[1])
                strokes.append(ss)
            if a.limit and len(names) >= a.limit:
                break
    total = len(names)
    rng = np.random.default_rng(seed_for("detexify"))
    keep = cap_per_class(names, a.detexify_cap, rng)
    names, strokes = [names[i] for i in keep], [strokes[i] for i in keep]
    y, classes = encode_labels(names)
    return render_all(strokes, seed_for("detexify")), y, classes, dict(
        native="online strokes (PostgreSQL dump, JSON [x,y,t] triples)",
        conversion=f"{total} samples capped at {a.detexify_cap} per symbol; bbox-fit, stroke width {GLYPH_WIDTH}px",
        url="https://github.com/kirel/detexify-data", license="ODbL",
        notes="HASYv2 was derived partly from this data, so the two sources overlap.")


def src_uji(raw, a):
    txt = zipfile.ZipFile(raw / "uji/uji2.zip").read("ujipenchars2.txt").decode("latin-1")
    names, strokes, cur = [], [], None
    for line in txt.splitlines():
        t = line.split()
        if not t or t[0].startswith("//"):
            continue
        if t[0] == "WORD":
            cur = []
            names.append(t[1])
            strokes.append(cur)
        elif t[0] == "POINTS" and cur is not None:
            cur.append(np.array(t[3:], float).reshape(-1, 2))
    ok = [i for i, s in enumerate(strokes) if s]
    names, strokes = [names[i] for i in ok], [strokes[i] for i in ok]
    y, classes = encode_labels(names)
    return render_all(strokes, seed_for("uji")), y, classes, dict(
        native="online strokes (pen tablet)", conversion=f"all samples; bbox-fit, stroke width {GLYPH_WIDTH}px",
        url="https://archive.ics.uci.edu/dataset/177", license="CC BY 4.0 (unverified)")


def src_pendigits(raw, a):
    z = zipfile.ZipFile(raw / "pendigits/pendigits.zip")
    names, strokes, cur, st = [], [], None, None
    for part in ("tra", "tes"):
        txt = subprocess.run(["gzip", "-dc"], input=z.read(f"pendigits-orig.{part}.Z"),
                             capture_output=True, check=True).stdout.decode("latin-1")
        for line in txt.splitlines():
            t = line.split()
            if not t:
                continue
            if t[0] == ".SEGMENT":
                cur = []
                names.append(t[-1].strip('"'))
                strokes.append(cur)
            elif t[0] == ".PEN_DOWN" and cur is not None:
                st = []
                cur.append(st)
            elif t[0] == ".PEN_UP":
                st = None
            elif st is not None and len(t) == 2 and not t[0].startswith("."):
                st.append((float(t[0]), float(t[1])))
    clean = []
    for s in strokes:  # tablet y axis points up
        clean.append([np.array(q) * [1, -1] for q in s if q])
    ok = [i for i, s in enumerate(clean) if s]
    names, clean = [names[i] for i in ok], [clean[i] for i in ok]
    y, classes = encode_labels(names)
    return render_all(clean, seed_for("pendigits")), y, classes, dict(
        native="online strokes (raw tablet trajectories, pendigits-orig)",
        conversion=f"train+test; y flipped, bbox-fit, stroke width {GLYPH_WIDTH}px",
        url="https://archive.ics.uci.edu/dataset/81", license="CC BY 4.0 (unverified)")


SOURCES = {
    "emnist": src_emnist, "hasy": src_hasy, "dhcd": src_dhcd, "kannada": src_kannada, "ahcd": src_ahcd,
    "banglalekha": src_banglalekha, "omniglot": src_omniglot, "quickdraw": src_quickdraw,
    "kanjivg": src_kanjivg, "mmah": src_mmah, "crohme": src_crohme, "detexify": src_detexify,
    "uji": src_uji, "pendigits": src_pendigits,
}


# ---------------------------------------------------------------------- output

def stats(X):
    ink = X >= 128
    border = ink[:, 0, :].any(1) | ink[:, -1, :].any(1) | ink[:, :, 0].any(1) | ink[:, :, -1].any(1)
    return dict(mean_pixel=round(float(X.mean()), 2), ink_fraction=round(float(ink.mean()), 4),
                touches_border=round(float(border.mean()), 4), blank=int((X.max((1, 2)) < 128).sum()))


def sheet(X, path, n=400, cols=20, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), min(n, len(X)), replace=False))
    rows = int(np.ceil(len(idx) / cols))
    g = np.full((rows * (SIZE + 1) + 1, cols * (SIZE + 1) + 1), 60, np.uint8)
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        g[1 + r * (SIZE + 1):1 + r * (SIZE + 1) + SIZE, 1 + c * (SIZE + 1):1 + c * (SIZE + 1) + SIZE] = X[i]
    Image.fromarray(g).resize((g.shape[1] * 2, g.shape[0] * 2), Image.NEAREST).save(path)


def cmd_build(a):
    raw, out = Path(a.raw), Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    for name in a.sources.split(","):
        t0 = time.time()
        X, y, classes, meta = SOURCES[name](raw, a)
        assert X.dtype == np.uint8 and X.shape[1:] == (SIZE, SIZE) and len(X) == len(y), (X.shape, len(y))
        ok = X.max((1, 2)) >= 128  # drop images with no visible ink
        dropped, X, y = int((~ok).sum()), X[ok], y[ok]
        meta = {"source": name, "n": len(X), "n_classes": len(classes), "synthetic": False,
                "dropped_blank": dropped, **meta, **stats(X)}
        np.savez_compressed(out / f"{name}.npz", images=X, labels=y, classes=np.array(classes))
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        sheet(X, out / "sheets" / f"{name}.png")
        print(f"{name:12s} n={len(X):7d} classes={len(classes):5d} mean={meta['mean_pixel']:6.2f} "
              f"ink={meta['ink_fraction']:.3f} border={meta['touches_border']:.3f} blank={meta['blank']} "
              f"({time.time() - t0:.0f}s)", flush=True)


def cmd_merge(a):
    src, out = Path(a.processed), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded = [n for n in a.exclude.split(",") if n]
    names = [n for n in SOURCES if n not in excluded and (src / f"{n}.npz").exists()]
    missing = [n for n in SOURCES if n not in names and n not in excluded]
    metas, Xs, ys, sid, off = [], [], [], [], 0
    for i, n in enumerate(names):
        d = np.load(src / f"{n}.npz")
        m = json.loads((src / f"{n}.json").read_text())
        m.update(source_id=i, offset=off, classes=[str(c) for c in d["classes"]])
        Xs.append(d["images"])
        ys.append(d["labels"])
        sid.append(np.full(len(d["images"]), i, np.uint8))
        off += len(d["images"])
        metas.append(m)
    X = np.concatenate(Xs)
    np.save(out / "images.npy", X)
    np.save(out / "source.npy", np.concatenate(sid))
    np.save(out / "label.npy", np.concatenate(ys))
    (out / "meta.json").write_text(json.dumps(dict(
        size=SIZE, polarity="white ink (255) on black (0)", n=len(X), excluded=excluded, sources=metas,
        files=dict(images="uint8 [N,32,32]", source="uint8 [N] index into sources",
                   label="int32 [N] index into that source's classes")), indent=1, ensure_ascii=False))
    sheet(X, out / "sheet_all.png", n=900, cols=30)
    for m in metas:
        print(f"{m['source']:12s} {m['n']:8d} {m['n_classes']:6d} classes  mean={m['mean_pixel']:6.2f} ink={m['ink_fraction']:.3f}")
    print(f"{'TOTAL':12s} {len(X):8d}   -> {out}/images.npy ({X.nbytes / 1e9:.2f} GB)")
    if excluded:
        print("EXCLUDED:", ", ".join(excluded))
    if missing:
        print("MISSING:", ", ".join(missing))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--sources", required=True, help="comma-separated: " + ",".join(SOURCES))
    b.add_argument("--limit", type=int, default=0, help="small smoke-test subset")
    b.add_argument("--quickdraw-per-class", type=int, default=1000)
    b.add_argument("--variants", type=int, default=8, help="renders per glyph for kanjivg / mmah")
    b.add_argument("--crohme-cap", type=int, default=2000, help="max symbols per class")
    b.add_argument("--detexify-cap", type=int, default=100, help="max samples per symbol")
    b.set_defaults(fn=cmd_build)
    m = sub.add_parser("merge")
    m.add_argument("--processed", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--exclude", default="omniglot",
                   help="comma-separated sources to leave out (Omniglot is held out for evaluation)")
    m.set_defaults(fn=cmd_merge)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
