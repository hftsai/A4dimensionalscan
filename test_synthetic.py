# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "scipy", "shapely", "pillow", "pillow-heif", "cadquery", "pymupdf"]
# ///
"""Accuracy test on simulated 12 MP phone photos of objects with known size.

    uv run test_synthetic.py [output folder] [case ...]
"""
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from shapely.geometry import Polygon

import a4scan
import layout as L

SIZE, F, K1 = (3024, 4032), 3000.0, 0.03            # about a 26 mm-equivalent phone lens


def circle(x, y, d, n=180):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[x + d / 2 * np.cos(t), y + d / 2 * np.sin(t)]


def rbox(x, y, w, h, r, deg):
    return a4scan.ring_points(dict(type="rectangle", center=[x, y], length=w, width=h, corner_radius=r, angle_deg=deg))


def bracket(x, y, deg):
    p = np.float64([[0, 0], [70, 0], [70, 20], [25, 20], [25, 55], [0, 55]]) - [30, 25]
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return p @ np.array([[c, s], [-s, c]]) + [x, y]


def blob():
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    r = 25 + 4 * np.cos(2 * t) + 2.5 * np.sin(3 * t)
    return np.c_[70 + r * np.cos(t), 105 + r * np.sin(t)]


# name: sheet, rings (outline, then holes), height, colour BGR, expected sizes, options
CASES = {
    "plate_2_holes": ("light", [rbox(72, 100, 80, 50, 5, 12), circle(50, 95.3, 6), circle(94, 104.7, 10)], 12,
                      (60, 50, 45), dict(length=80, width=50, corner_radius=5, holes=[6, 10]), {}),
    "cylinder": ("light", [circle(68, 110, 40)], 30, (40, 40, 190), dict(diameter=40), {}),
    "white_box": ("dark", [rbox(75, 100, 60, 35, 0, -20)], 20, (235, 240, 240), dict(length=60, width=35), {}),
    "bracket": ("light", [bracket(70, 105, 8)], 8, (150, 90, 30), dict(bbox=(70, 55), corners=6), {}),
    "blob": ("light", [blob()], 10, (50, 130, 40), {}, {}),
    "top_only_known_height": ("light", [rbox(72, 100, 80, 50, 5, 12)], 20, (60, 50, 45),
                              dict(length=80, width=50, corner_radius=5), dict(only_top=True)),
    "print_97_percent": ("light", [rbox(70, 100, 60, 35, 0, 5)], 15, (60, 50, 45), dict(length=60, width=35),
                         dict(ruler=.97)),
    # Not a prism: the tool must say so instead of returning a confident wrong block
    "cone_must_warn": ("light", [circle(70, 105, 50)], 30, (60, 50, 45), {}, dict(taper=.7)),
}


def camera(tilt, az, dist, roll):
    """Camera looking at the sheet centre; returns rvec, tvec."""
    t, a = math.radians(tilt), math.radians(az)
    target = np.array([L.WORK_W / 2, L.WORK_H / 2, 0])
    C = target + dist * np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
    fwd = (target - C) / dist
    up = np.array([math.sin(math.radians(roll)), -math.cos(math.radians(roll)), 0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    return cv2.Rodrigues(R)[0], -R @ C


def render(sheet_img, spp, rings, h, colour, pose, seed, s, taper=0):
    w, hh = SIZE
    K = np.array([[F, 0, w / 2 - .5], [0, F, hh / 2 - .5], [0, 0, 1.]])
    dist = np.array([K1, 0, 0, 0, 0.])
    rv, tv = pose
    R = cv2.Rodrigues(rv)[0]
    # Sheet: undistort every pixel, intersect its ray with z = 0
    yy, xx = np.mgrid[:hh, :w].astype(np.float32)
    x, y = (xx - float(K[0, 2])) / F, (yy - float(K[1, 2])) / F
    ux, uy = x.copy(), y.copy()
    for _ in range(4):
        q = 1 + K1 * (ux * ux + uy * uy)
        ux, uy = x / q, y / q
    G = np.linalg.inv(np.c_[R[:, 0], R[:, 1], tv]).astype(np.float32)
    den = G[2, 0] * ux + G[2, 1] * uy + G[2, 2]
    mx = (((G[0, 0] * ux + G[0, 1] * uy + G[0, 2]) / den) / s + L.WORK_X) * spp - .5
    my = (((G[1, 0] * ux + G[1, 1] * uy + G[1, 2]) / den) / s + L.WORK_Y) * spp - .5
    img = cv2.remap(sheet_img, np.float32(mx), np.float32(my), cv2.INTER_LINEAR, borderValue=(120, 150, 175)).astype(np.float32)

    # fillPoly also paints its boundary pixels: inset by half a (supersampled) pixel
    grown = Polygon(rings[0], rings[1:]).buffer(-.25 * np.linalg.norm(tv) / F, join_style="mitre")
    rings = [np.array(q.coords)[:-1] for q in (grown.exterior, *grown.interiors)]

    def fill(mask, z, shift=(0, 0)):
        mid = rings[0].mean(0)
        polys = [np.round(cv2.projectPoints(np.c_[(r - mid) * (1 - taper * z / h) + mid + shift, np.full(len(r), -z)], rv, tv, K, dist)[0] * 32
                          + 8).astype(np.int32) for r in rings]    # 2x supersampled, 4 fraction bits
        cv2.fillPoly(mask, polys, 255, cv2.LINE_8, 4)

    def layer(zs, shadow=False):
        m = np.zeros((hh * 2, w * 2), np.uint8)
        for z in zs:
            fill(m, 0 if shadow else z, (.35 * z, .25 * z) if shadow else (0, 0))
        return cv2.resize(m, (w, hh), interpolation=cv2.INTER_AREA)[..., None].astype(np.float32) / 255

    zs = np.linspace(0, h, max(12, int(h * 10)))
    sh = cv2.GaussianBlur(layer(zs, True), (0, 0), 12)[..., None]
    img *= 1 - .22 * sh                                              # soft shadow
    wall, top = layer(zs), layer([h])
    c = np.float32(colour)
    img = img * (1 - wall) + c * .75 * wall
    img = img * (1 - top) + c * top
    img *= (1 - .18 * xx / w - .08 * yy / hh)[..., None]             # uneven light
    img = cv2.GaussianBlur(img, (0, 0), 1.1)
    img += np.random.default_rng(seed).normal(0, 3, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def run(job):
    name, root = job
    cv2.setNumThreads(2)
    t0 = time.time()
    sheet, rings, h, colour, want, opt = CASES[name]
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    spp = 400 / 25.4
    pm = pymupdf.open(Path(__file__).with_name(f"A4SCAN_{sheet}.pdf"))[0].get_pixmap(dpi=400)
    page = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, 3)[..., ::-1].copy()
    poses = [camera(4, 60, 430, 3)]
    if not opt.get("only_top"):
        poses += [camera(45, 20, 470, 4), camera(48, 140, 480, -6), camera(42, 260, 470, 2)]
    files = []
    for i, p in enumerate(poses):
        im = render(page, spp, rings, h, colour, p, i, opt.get("ruler", 1), opt.get("taper", 0))
        files.append(out / f"photo{i + 1}.jpg")
        files[-1].write_bytes(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    s = opt.get("ruler", 1)
    want_qr = {L.qr_payload(sheet, c) for c in ("TL", "TR", "BL", "BR")}
    qr = [len(want_qr & set(cv2.QRCodeDetectorAruco().detectAndDecodeMulti(cv2.imread(str(f)))[1])) for f in files]
    t1 = time.time()
    r = a4scan.measure(files, out, height=h if opt.get("only_top") else None, scale=(s, s))

    import cadquery as cq
    box = cq.importers.importStep(str(out / "object.step")).val()
    txt = (out / "description.txt").read_text(encoding="utf-8-sig")
    assert f"高：{r['overall']['height']:.2f}" in txt and all(w in txt for w in r["warnings"]), txt
    if opt.get("taper"):
        warned = any("直線拉伸" in w for w in r["warnings"])
        return name, warned and max(qr) > 0, [], float("nan"), r["outline"]["type"], r, (t1 - t0, time.time() - t1), qr
    truth = Polygon(rings[0], rings[1:]).area * h
    o, rows = r["outline"], []
    rows.append(("height", h, r["overall"]["height"]))
    for k in ("length", "width", "corner_radius", "diameter"):
        if k in want:
            rows.append((k, want[k], o.get(k, float("nan"))))
    for k, d in enumerate(want.get("holes", [])):
        got = sorted(q.get("diameter", float("nan")) for q in r["holes"])
        rows.append((f"hole {k + 1}", d, got[k] if k < len(got) else float("nan")))
    if "corners" in want:
        rows.append(("corner count", want["corners"], len(o.get("points", []))))
    if "bbox" in want:
        rows += [("overall length", want["bbox"][0], r["overall"]["length"]),
                 ("overall width", want["bbox"][1], r["overall"]["width"])]
    vol = 100 * (box.Volume() / truth - 1)
    ok = all(abs(g - w) <= (1.0 if k == "corner_radius" else .5) for k, w, g in rows) and abs(vol) < 4 and max(qr) > 0
    return name, ok, rows, vol, o["type"], r, (t1 - t0, time.time() - t1), qr


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="a4scan_")
    names = sys.argv[2:] or list(CASES)
    bad = 0
    with ProcessPoolExecutor(max(1, min(8, os.cpu_count() // 3, len(names)))) as ex:
        for name, ok, rows, vol, kind, r, dt, qr in ex.map(run, [(n, root) for n in names]):
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {name}: fitted as {kind}, STEP volume {vol:+.1f}%, "
                  f"prism_match {r['prism_match']}, render {dt[0]:.0f}s, measure {dt[1]:.0f}s, "
                  f"QR codes read per photo {qr}")
            for k, w, g in rows:
                print(f"     {k:15s} true {w:7.2f}  measured {g:7.2f}  error {g - w:+.2f} mm")
            for w in r["warnings"]:
                print("     !", w)
    print("photos and results in", root)
    sys.exit(bool(bad))
