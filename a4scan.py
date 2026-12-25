# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["opencv-python-headless", "numpy", "scipy", "shapely", "pillow", "pillow-heif", "cadquery"]
# ///
"""Measure an object photographed on an A4SCAN sheet and export it as STEP.

    uv run a4scan.py top.jpg side1.jpg side2.jpg side3.jpg   # height is solved
    uv run a4scan.py top.jpg --height 12.5                   # height is given
    uv run a4scan.py scan.png --scan --height 3              # flatbed scanner

Model: the object is a prism, i.e. one outline (with through-holes) extruded
upwards. "prism_match" in the result says how well the photos agree with that.
"""
import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from shapely.geometry import LinearRing, Point, Polygon

import layout as L

TOP_TILT = 20          # degrees; photos flatter than this define the outline
FINE, COARSE = 0.1, 0.4  # mm per pixel
FIT_TOL = 0.3          # mm; 95th percentile residual for accepting a shape


class ScanError(Exception):
    pass


# ---------------------------------------------------------------- photos

class Photo:
    def __init__(self, path, scale):
        self.path = Path(path)
        if self.path.suffix.lower() in (".heic", ".heif"):
            import pillow_heif
            pillow_heif.register_heif_opener()
        im = Image.open(self.path)
        self.dpi = im.info.get("dpi")
        self.f35 = im.getexif().get_ifd(0x8769).get(41989) or None
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.width > im.height:   # one orientation, so one camera model fits all
            im = im.transpose(Image.Transpose.ROTATE_90)
        self.img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        self.size = (im.width, im.height)
        self._detect(scale)

    def _detect(self, scale):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, L.DICT_NAME))
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(gray)
        ids = [] if ids is None else [int(i) for i in ids.ravel()]
        sheets = {s: sum(i in L.markers(s) for i in ids) for s in L.ID_OFFSET}
        self.sheet = max(sheets, key=sheets.get)
        known = L.marker_corners(self.sheet)
        use = [(c.reshape(4, 2), known[i]) for c, i in zip(corners, ids) if i in known]
        if len(use) < 4:
            raise ScanError(f"{self.path.name}: only {len(use)} markers found; need at least 4, "
                            "well spread. Get the whole sheet in frame, sharp and unobstructed.")
        px = np.concatenate([u[0] for u in use]).astype(np.float32)
        mm = np.concatenate([np.float32(u[1]) for u in use]) * np.float32(scale)
        # Loose gate: drops misread markers, keeps ordinary lens distortion
        _, ok = cv2.findHomography(mm, px, cv2.RANSAC, max(self.size) / 200)
        ok = ok.ravel().astype(bool)
        self.px, self.mm, self.n_markers = px[ok], mm[ok], int(ok.sum() // 4)
        self.K, self.dist = None, np.zeros(5)

    def f_guess(self):
        return (self.f35 or 26) * math.hypot(*self.size) / 43.27

    def set_camera(self, K, dist):
        self.K, self.dist = K, dist
        obj = np.c_[self.mm, np.zeros(len(self.mm))].astype(np.float64)
        _, r, t = cv2.solvePnP(obj, self.px.astype(np.float64), K, dist)
        r, t = cv2.solvePnPRefineLM(obj, self.px.astype(np.float64), K, dist, r, t)
        self.r, self.t = r, t
        R = cv2.Rodrigues(r)[0]
        C = (-R.T @ t).ravel()
        self.nadir, self.D = C[:2], -C[2]          # world z points into the page
        self.tilt = math.degrees(math.acos(min(1, abs(R[2, 2]))))
        proj = cv2.projectPoints(obj, r, t, K, dist)[0].reshape(-1, 2)
        self.rms = float(np.sqrt(((proj - self.px) ** 2).sum(1).mean()))
        self.H = K @ np.c_[R[:, 0], R[:, 1], t.ravel()]

    def set_flat(self):
        """Flatbed scan: no perspective, hence no parallax."""
        self.H, _ = cv2.findHomography(self.mm, self.px)
        p = cv2.perspectiveTransform(self.mm[None], self.H)[0]
        self.rms = float(np.sqrt(((p - self.px) ** 2).sum(1).mean()))
        self.nadir, self.D, self.tilt = np.zeros(2), math.inf, 0.0

    def to_px(self, xy, z=0.0):
        xy = np.asarray(xy, float).reshape(-1, 2)
        if self.K is None:
            return cv2.perspectiveTransform(xy[None], self.H)[0]
        obj = np.c_[xy, np.full(len(xy), -z)]
        return cv2.projectPoints(obj, self.r, self.t, self.K, self.dist)[0].reshape(-1, 2)

    def rectify(self, x0, y0, w, h, res):
        """Metric top view of the sheet plane; pixel (0,0) is centred on (x0,y0)+res/2."""
        n = (int(round(h / res)), int(round(w / res)))
        yy, xx = np.mgrid[:n[0], :n[1]]
        xy = np.c_[(xx.ravel() + .5) * res + x0, (yy.ravel() + .5) * res + y0]
        m = self.to_px(xy).astype(np.float32).reshape(*n, 2)
        step = abs(m[n[0] // 2, n[1] // 2 + 1] - m[n[0] // 2, n[1] // 2]).max()
        src = cv2.GaussianBlur(self.img, (0, 0), step / 2.5) if step > 1.5 else self.img
        return cv2.remap(src, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def calibrate(photos, warn):
    """Solve focal length from tilted photos; fall back to EXIF for flat ones."""
    groups = {}
    for p in photos:
        groups.setdefault(p.size, []).append(p)
    for size, g in groups.items():
        f = next((p for p in g if p.f35), g[0]).f_guess()
        K = np.array([[f, 0, size[0] / 2 - .5], [0, f, size[1] / 2 - .5], [0, 0, 1.]])
        for p in g:
            p.set_camera(K, np.zeros(5))
        if max(p.tilt for p in g) >= 15:
            flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
                     cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
                     cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
            if len(g) < 3:
                flags |= cv2.CALIB_FIX_K1
            obj = [np.c_[p.mm, np.zeros(len(p.mm))].astype(np.float32) for p in g]
            _, K, dist, _, _ = cv2.calibrateCamera(obj, [p.px for p in g], size, K, np.zeros(5), flags=flags)
            for p in g:
                p.set_camera(K, dist)
        elif not any(p.f35 for p in g):
            warn("沒有斜拍照片，照片裡也沒有焦距資訊，因此假設是等效 26 mm 的手機鏡頭，視差修正只是近似值。")


# ---------------------------------------------------------------- segmentation

def silhouette(photo, scale, threshold=None):
    """Object probability (0..1) over the work area at FINE resolution."""
    W, H = L.WORK_W * scale[0], L.WORK_H * scale[1]
    im = photo.rectify(0, 0, W, H, FINE).astype(np.float32)
    im = cv2.GaussianBlur(im, (0, 0), 1)
    h, w = im.shape[:2]
    small = cv2.resize(im, (w // 10, h // 10), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    yy, xx = np.mgrid[:sh, :sw]
    ring = np.minimum.reduce([yy, xx, sh - 1 - yy, sw - 1 - xx])
    ring = (ring >= 1) & (ring < 9)

    def basis(y, x):
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    A = basis(yy / sh, xx / sw).astype(np.float32)
    # White reference: the paper just outside the work area
    pad = photo.rectify(-8 * scale[0], 0, 156 * scale[0], H, .5).astype(np.float32)
    white = np.percentile(np.r_[pad[:, :8].reshape(-1, 3), pad[:, -8:].reshape(-1, 3)], 75, axis=0)
    # Background = smooth surface, starting from the rim and growing inwards
    med = np.median(small[ring], axis=0)
    ok = ring & (np.abs(small - med).max(-1) < .15 * white.max())
    for _ in range(6):
        coef = np.linalg.lstsq(A[ok], small[ok], rcond=None)[0]
        ok = np.abs(small - A @ coef).max(-1) < .06 * white.max()
        ok |= ring & (np.abs(small - A @ coef).max(-1) < .1 * white.max())
    bg = cv2.resize((A @ coef).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    d = np.abs(im - bg).max(-1) / white.max()

    if threshold is None:
        u8 = np.clip(d * 255, 0, 255).astype(np.uint8)
        otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_OTSU)[0] / 255
        core = d[d > max(otsu, .1)]
        if core.size < 400:
            raise ScanError(f"{photo.path.name}: no object stands out from the {photo.sheet} background. "
                            "Try the other sheet, or --threshold.")
        # Half contrast puts the edge in the right place on a blurred boundary
        threshold = float(np.clip(np.median(core) / 2, .1, .5))
    m = (d > threshold).astype(np.uint8)
    e = 6                                            # ignore the printed frame line
    m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)       # removes grid lines
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise ScanError(f"{photo.path.name}: no object found in the work area.")
    big = 1 + int(np.argmax(st[1:, 4]))
    x, y, bw, bh = st[big][:4]
    photo.touches = x <= e or y <= e or x + bw >= w - e or y + bh >= h - e
    photo.others = int((st[1:, 4] > 1000).sum() - 1)
    m = (lab == big).astype(np.uint8)
    inv = cv2.connectedComponentsWithStats(1 - m, connectivity=4)   # drop specks, keep holes
    for i in range(1, inv[0]):
        if inv[2][i][4] < 1.5 / FINE ** 2:
            m[inv[1] == i] = 1
    photo.threshold = threshold
    return _sharpen(m, d).astype(np.float32)


def _sharpen(m, d):
    """Move the edge to half of the *local* contrast, so that contact shadows and
    unevenly coloured objects do not push it outwards."""
    k = np.ones((7, 7), np.uint8)
    inner, outer = cv2.erode(m, k), 1 - cv2.dilate(m, k)

    def level(where):
        where = where.astype(np.float32)
        return cv2.GaussianBlur(d * where, (0, 0), 5) / (cv2.GaussianBlur(where, (0, 0), 5) + 1e-6)

    band = (inner == 0) & (outer == 0)
    lo, hi = level(outer), level(inner)
    band &= hi > lo + .08
    out = m.copy()
    out[band] = d[band] > (lo + hi)[band] / 2
    return cv2.medianBlur(out, 5)


# ---------------------------------------------------------------- prism geometry

def _warp(mask, photo, z, res, inverse, border):
    """Move a mask between the height-z plane and its shadow on the sheet plane."""
    k = 1.0 if math.isinf(photo.D) else photo.D / (photo.D - z)
    if not inverse:
        k = 1 / k
    c = (photo.nadir - photo.origin) / res - .5
    M = np.float64([[k, 0, c[0] * (1 - k)], [0, k, c[1] * (1 - k)]])
    return cv2.warpAffine(mask, M, mask.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderValue=border)


def _levels(photo, h, res, shape):
    if math.isinf(photo.D):
        return [0.0]
    corners = np.array([[0, 0], [shape[1], 0], [0, shape[0]], [shape[1], shape[0]]]) * res
    reach = np.linalg.norm(corners + photo.origin - photo.nadir, axis=1).max() / photo.D
    return np.linspace(0, h, int(np.clip(math.ceil(h * reach / res), 2, 80)))


def carve(photos, masks, h, res):
    """Largest footprint whose extrusion to height h fits in every silhouette."""
    tops = [i for i, p in enumerate(photos) if p.tilt < TOP_TILT] or range(len(photos))
    out = np.ones_like(masks[0])
    for i, (p, m) in enumerate(zip(photos, masks)):
        if i not in tops:             # tilted views only trim gross excess
            r = int(round(.8 / res))
            m = cv2.dilate(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        for z in _levels(p, h, res, m.shape):
            # beyond the work area nothing is known, so a cut-off silhouette must not carve
            out = np.minimum(out, _warp(m, p, z, res, True, float(p.touches)))
    return out


def predict(foot, photo, h, res):
    out = np.zeros_like(foot)
    for z in _levels(photo, h, res, foot.shape):
        out = np.maximum(out, _warp(foot, photo, z, res, False, 0.0))
    return out


def mismatch(photos, masks, h, res):
    foot = carve(photos, masks, h, res)
    return [float(np.abs(predict(foot, p, h, res) - m).sum() / m.sum()) for p, m in zip(photos, masks)]


def solve_height(photos, masks, hmax):
    s = [cv2.resize(m, None, fx=FINE / COARSE, fy=FINE / COARSE, interpolation=cv2.INTER_AREA) for m in masks]

    def cost(h):
        return sum(mismatch(photos, s, h, COARSE))

    hs = np.geomspace(.5, hmax, 36)
    c = [cost(h) for h in hs]
    i = int(np.argmin(c))
    lo, hi = hs[max(i - 1, 0)], hs[min(i + 1, len(hs) - 1)]
    for _ in range(2):
        g = np.linspace(lo, hi, 11)
        c = [cost(h) for h in g]
        i = int(np.argmin(c))
        lo, hi = g[max(i - 1, 0)], g[min(i + 1, 10)]
    a = np.polyfit(g - g[i], c, 2)                    # parabola through the final bracket
    best = g[i] - a[1] / (2 * a[0]) if a[0] > 0 else g[i]
    return float(np.clip(best, g[0], g[-1]))


# ---------------------------------------------------------------- shape fitting

def crop(photos, masks):
    """Keep only the region the silhouettes occupy; sizes stay multiples of 8 pixels."""
    any_ = np.maximum.reduce(masks)
    ys, xs = np.nonzero(any_.any(1))[0], np.nonzero(any_.any(0))[0]
    y0, x0 = max(0, ys[0] - 16) // 8 * 8, max(0, xs[0] - 16) // 8 * 8
    y1 = y0 + min((ys[-1] + 24 - y0) // 8, (any_.shape[0] - y0) // 8) * 8
    x1 = x0 + min((xs[-1] + 24 - x0) // 8, (any_.shape[1] - x0) // 8) * 8
    for p in photos:
        p.origin = np.array([x0, y0]) * FINE
    return [m[y0:y1, x0:x1].copy() for m in masks]


def outline_polygon(foot, origin):
    cs, tree = cv2.findContours((foot > .5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ScanError("The silhouettes do not agree on any footprint. Check that the object did not "
                        "move between photos, and inspect the check images.")
    outer = max((i for i in range(len(cs)) if tree[0][i][3] < 0), key=lambda i: cv2.contourArea(cs[i]))
    ring = lambda c: (c.reshape(-1, 2) + .5) * FINE + origin
    holes = [ring(cs[i]) for i in range(len(cs))
             if tree[0][i][3] == outer and cv2.contourArea(cs[i]) * FINE ** 2 > 1.5]
    # findContours walks pixel centres; the true edge is half a pixel further out
    p = Polygon(ring(cs[outer]), holes).buffer(FINE / 2, join_style="mitre")
    return p if p.geom_type == "Polygon" else max(p.geoms, key=lambda q: q.area)


def _resample(xy, step):
    r = LinearRing(xy)
    n = max(12, int(r.length / step))
    return np.array([r.interpolate(i / n, normalized=True).coords[0] for i in range(n)])


def _rbox(q, pts):
    cx, cy, a, b, ang, r = q
    c, s = math.cos(ang), math.sin(ang)
    d = pts - [cx, cy]
    u = np.abs(np.c_[d @ [c, s], d @ [-s, c]]) - [a - r, b - r]
    return np.linalg.norm(np.maximum(u, 0), axis=1) + np.minimum(u.max(1), 0) - r


def _p95(ring, pts):
    r = LinearRing(ring)
    return float(np.percentile([r.distance(Point(p)) for p in pts], 95))


def fit_ring(xy):
    """Simplest shape that explains a closed contour: circle, (rounded) rectangle, polygon, spline."""
    pts = _resample(xy, .3)
    A = np.c_[2 * pts, np.ones(len(pts))]
    cx, cy, k = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    r = math.sqrt(k + cx * cx + cy * cy)
    err = float(np.percentile(np.abs(np.hypot(*(pts - [cx, cy]).T) - r), 95))
    if err < min(FIT_TOL, .06 * r + .05):
        return dict(type="circle", center=[cx, cy], diameter=2 * r, fit_error=err)

    (bx, by), (bw, bh), deg = cv2.minAreaRect(pts.astype(np.float32))
    a, b, best = bw / 2, bh / 2, None
    for frac in (.05, .4, .9):
        q0 = [bx, by, a, b, math.radians(deg), frac * min(a, b)]
        lim = ([-np.inf] * 2 + [.1, .1, -np.inf, 0], [np.inf] * 5 + [min(a, b) * 1.02])
        s = least_squares(lambda q: _rbox(q, pts), q0, bounds=lim, loss="soft_l1", f_scale=.1)
        best = s if best is None or s.cost < best.cost else best
    err = float(np.percentile(np.abs(_rbox(best.x, pts)), 95))
    if err < FIT_TOL:
        cx, cy, a, b, ang, r = best.x
        if b > a:
            a, b, ang = b, a, ang + math.pi / 2
        ang = (math.degrees(ang) + 90) % 180 - 90
        r = 0.0 if r < .7 else min(r, b)              # the 0.7 mm mask opening rounds true corners
        return dict(type="rectangle", center=[cx, cy], length=2 * a, width=2 * b, angle_deg=ang,
                    corner_radius=r, fit_error=err)

    v = cv2.approxPolyDP(pts.astype(np.float32), .45, True).reshape(-1, 2).astype(float)
    # Two vertices under 1 mm apart are one blurred corner, not a real edge
    v = v[np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1) > 1.0]
    if 3 <= len(v) <= 16:
        idx = [int(np.argmin(((pts - q) ** 2).sum(1))) for q in v]
        lines = []
        for i, j in zip(idx, idx[1:] + idx[:1]):
            seg = pts[i:j + 1] if j > i else np.r_[pts[i:], pts[:j + 1]]
            t = max(1, len(seg) // 8)                 # corners are blurred: fit the middle
            seg = seg[t:-t] if len(seg) > 2 * t + 2 else seg
            m = seg.mean(0)
            lines.append((m, np.linalg.svd(seg - m)[2][0]))
        new = []
        for i, q in enumerate(v):
            (m0, d0), (m1, d1) = lines[i - 1], lines[i]
            det = d0[0] * d1[1] - d0[1] * d1[0]
            if abs(det) > .1:
                e = m1 - m0
                p = m0 + d0 * (e[0] * d1[1] - e[1] * d1[0]) / det
                q = p if np.linalg.norm(p - q) < 1.5 else q
            new.append(q)
        err = _p95(new, pts)
        if err < FIT_TOL and Polygon(new).is_valid:
            return dict(type="polygon", points=np.array(new).tolist(), fit_error=err)

    p = _resample(xy, .5)
    p = gaussian_filter1d(p, 1.5, axis=0, mode="wrap")
    q = p[np.linspace(0, len(p), min(90, max(12, len(p) // 5)), endpoint=False).astype(int)]
    return dict(type="spline", points=q.tolist(), fit_error=_p95(q, pts))


def ring_points(s):
    """Dense points along a fitted shape, for drawing and area."""
    if s["type"] == "circle":
        t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        return np.array(s["center"]) + s["diameter"] / 2 * np.c_[np.cos(t), np.sin(t)]
    if s["type"] == "rectangle":
        a, b, r = s["length"] / 2, s["width"] / 2, max(s["corner_radius"], 1e-6)
        t = np.linspace(0, np.pi / 2, 12)
        arc = np.c_[np.cos(t), np.sin(t)] * r
        q = []
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            c, n = math.cos(i * math.pi / 2), math.sin(i * math.pi / 2)
            q.append(arc @ np.array([[c, n], [-n, c]]) + [sx * (a - r), sy * (b - r)])
        g = math.radians(s["angle_deg"])
        R = np.array([[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]])
        return np.concatenate(q) @ R + s["center"]
    return np.array(s["points"])


# ---------------------------------------------------------------- output

def cad_frame(outer):
    """(map from sheet to CAD x/y, rotation): origin at the part centre, y up."""
    ring = ring_points(outer)
    if outer["type"] == "rectangle":
        origin, g = np.array(outer["center"]), math.radians(outer["angle_deg"])
    else:
        origin, g = (ring.min(0) + ring.max(0)) / 2, 0.0
        if outer["type"] == "circle":
            origin = np.array(outer["center"])
    c, s = math.cos(g), math.sin(g)

    def cad(p):                                       # page y runs down, CAD y runs up
        d = np.asarray(p, float).reshape(-1, 2) - origin
        return [(float(x), float(y)) for x, y in np.c_[d @ [c, s], -(d @ [-s, c])]]

    return cad, g


def export_step(outer, holes, h, path):
    import cadquery as cq
    cad, g = cad_frame(outer)

    def solid(q):
        wp = cq.Workplane("XY")
        if q["type"] == "circle":
            return wp.center(*cad(q["center"])[0]).circle(q["diameter"] / 2).extrude(h)
        if q["type"] == "rectangle":
            r, ln, wd = q["corner_radius"], q["length"], q["width"]
            wp = wp.transformed(offset=(*cad(q["center"])[0], 0),
                                rotate=(0, 0, math.degrees(g) - q["angle_deg"]))
            if r > wd / 2 - .05:
                if ln - wd < .1:
                    return wp.circle(wd / 2).extrude(h)
                return wp.slot2D(ln, wd).extrude(h)
            b = wp.rect(ln, wd).extrude(h)
            return b.edges("|Z").fillet(r) if r else b
        if q["type"] == "polygon":
            return wp.polyline(cad(q["points"])).close().extrude(h)
        return wp.spline(cad(q["points"]), periodic=True).close().extrude(h)

    body = solid(outer)
    for q in holes:
        body = body.cut(solid(q))
    cq.exporters.export(body, str(path))
    v = body.val()
    if not v.isValid():
        raise ScanError("The STEP solid is not valid; inspect the outline in the check images.")
    return v.Volume()


def label(s):
    if s["type"] == "circle":
        return f"D {s['diameter']:.2f}"
    if s["type"] == "rectangle":
        r = f" R{s['corner_radius']:.1f}" if s["corner_radius"] else ""
        return f"{s['length']:.2f} x {s['width']:.2f}{r}"
    (_, _), side, _ = cv2.minAreaRect(ring_points(s).astype(np.float32))
    return f"{max(side):.2f} x {min(side):.2f} overall"


def draw_check(photo, shapes, h, path):
    """The fitted solid drawn over the original photo: green = base, red = top."""
    im = photo.img.copy()
    t = max(2, max(im.shape) // 1200)
    for i, s in enumerate(shapes):
        ring = ring_points(s)
        for z, col in ((0, (0, 200, 0)), (h or 0, (0, 0, 255))):
            cv2.polylines(im, [np.round(photo.to_px(ring, z)).astype(int)], True, col, t, cv2.LINE_AA)
        at = photo.to_px(ring[np.argmin(ring[:, 1])], h or 0)[0]
        fs = max(im.shape) / 2200
        pos = (int(at[0]), int(at[1] - 12 * t))
        for col, w in (((255, 255, 255), 5 * t), ((160, 0, 160), int(1.4 * t))):
            cv2.putText(im, label(s), pos, cv2.FONT_HERSHEY_SIMPLEX, fs, col, w, cv2.LINE_AA)
    k = 1600 / max(im.shape)
    if k < 1:
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    write(path, im)


def write(path, im):                                  # cv2.imwrite fails on non-ASCII Windows paths
    Path(path).write_bytes(cv2.imencode(Path(path).suffix, im)[1].tobytes())


def describe(r, name):
    """Plain-language summary of a result, for people and for LLMs."""
    o, h = r["overall"], r["overall"]["height"]
    cad, _ = cad_frame(r["outline"])

    def shape(s):
        if s["type"] == "circle":
            return f"圓形，直徑 {s['diameter']:.2f} mm"
        if s["type"] == "rectangle":
            t = f"矩形，{s['length']:.2f} × {s['width']:.2f} mm"
            return t + (f"，圓角半徑 {s['corner_radius']:.2f} mm" if s["corner_radius"] else "，直角")
        n = len(s["points"])
        return f"{n} 邊形" if s["type"] == "polygon" else f"不規則曲線輪廓（{n} 個控制點）"

    t = [f"物件量測說明：{name}", "=" * 40, f"量測日期：{date.today().isoformat()}", "單位：mm", "",
         "【整體尺寸】", f"長：{o['length']:.2f}", f"寬：{o['width']:.2f}",
         f"高：{h:.2f}（{'使用者提供' if r['height_source'] == 'given' else '由照片解算'}）" if h else "高：未知"]
    t += ["", "【外形】", shape(r["outline"])]
    if r["outline"]["type"] == "polygon":
        t += ["頂點座標 (X, Y)："] + [f"  {i}. ({x:.2f}, {y:.2f})" for i, (x, y) in
                                 enumerate(cad(r["outline"]["points"]), 1)]
    t += ["", f"【貫穿孔】{len(r['holes'])} 個"]
    for i, q in enumerate(r["holes"], 1):
        at = q.get("center") or np.mean(q["points"], axis=0)
        x, y = cad(at)[0]
        t.append(f"  {i}. {shape(q)}，中心 ({x:.2f}, {y:.2f})")
    t += ["", "【面積與體積】", f"底面積：{r['footprint_area_mm2']:.1f} mm²"]
    if h:
        t.append(f"體積：{r['volume_mm3'] / 1000:.2f} cm³（以實心計算）")
    t += ["", "【座標系】", ("與 STEP 檔相同：" if h else "") + "原點在外形中心，X 向右、Y 向上，底面 Z = 0。",
          "", "【可信度】"]
    if r["prism_match"] is not None:
        t.append(f"與照片吻合度：{r['prism_match']:.1%}（低於 95% 時，形狀不適合直線拉伸）")
    sx, sy = r["print_scale"]
    t.append(f"列印比例：已確認，尺規 100 mm 實際為 {sx * 100:g} × {sy * 100:g} mm" if r["print_scale_confirmed"]
             else "列印比例：未確認。請用真的尺量紙上的 0–100 mm，若不是 100 mm，所有尺寸都要修正。")
    t += [f"照片：{p['file']}（傾斜 {p['tilt_deg']:.0f} 度，{p['markers']} 個定位標記，誤差 {p['marker_error_px']:.1f} px）"
          for p in r["photos"]]
    t += ["", "【注意事項】"] + ([f"- {w}" for w in r["warnings"]] or ["無"])
    return "\n".join(t) + "\n"


def rounded(o, n=3):
    if isinstance(o, dict):
        return {k: rounded(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [rounded(v, n) for v in o]
    return round(float(o), n) if isinstance(o, (float, np.floating)) else o


def measure(paths, out, height=None, scan=False, scale=None, threshold=None, fill_holes=False):
    out, warnings, confirmed = Path(out), [], scale is not None
    scale = scale or (1.0, 1.0)
    warn = warnings.append
    out.mkdir(parents=True, exist_ok=True)
    photos = [Photo(p, scale) for p in paths]
    if len({p.sheet for p in photos}) > 1:
        raise ScanError("The photos show different sheets; use one sheet per object.")
    if scan:
        for p in photos:
            p.set_flat()
            if p.dpi and p.dpi[0] > 72:
                a, b, c = p.to_px([[0, 0], [100, 0], [0, 100]])
                got = [np.linalg.norm(b - a) / float(p.dpi[0]) * 25.4, np.linalg.norm(c - a) / float(p.dpi[0]) * 25.4]
                if max(abs(g - 100) for g in got) > .4:
                    warn(f"依掃描器 DPI 推算，紙上的 100 mm 實際是 {got[0]:.2f} × {got[1]:.2f} mm。"
                         "若 DPI 正確，請用 --ruler 帶入這兩個值重跑。")
    else:
        calibrate(photos, warn)
    for p in photos:
        if p.rms > max(p.size) / 2000:
            warn(f"{p.path.name}：標記誤差 {p.rms:.1f} px 偏高，請確認紙是平的、照片沒有裁切。")
    masks = [silhouette(p, scale, threshold) for p in photos]
    for p in photos:
        if p.touches and p.tilt < TOP_TILT:
            warn(f"{p.path.name}：物件碰到工作區邊緣，輪廓被截斷。")
        if p.others > 0:
            warn(f"{p.path.name}：忽略了 {p.others} 個較小的物件，只量最大的一個。")
    if fill_holes:
        for i, m in enumerate(masks):
            cs = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            masks[i] = cv2.drawContours(np.zeros_like(m), cs, -1, 1.0, -1)

    masks = crop(photos, masks)
    source = "given"
    if height is None:
        if max(p.tilt for p in photos) >= 25:
            height, source = solve_height(photos, masks, min(200, .5 * min(p.D for p in photos))), "solved from photos"
        else:
            source = "unknown"
            warn("高度未知：沒有傾斜 25 度以上的照片。輪廓以紙面高度計算，物件越高會越偏大。"
                 "請加拍斜角照片或用 --height 指定高度。這次沒有輸出 STEP。")
    h = height or 0.0
    if all(p.tilt >= TOP_TILT for p in photos):
        warn("沒有正上方的照片，輪廓精度較差。")
    match = 1 - max(mismatch(photos, masks, h, FINE)) if height else None
    if match is not None and match < .95:
        warn(f"照片與「直線拉伸」形狀只有 {match:.0%} 吻合，物件可能有階梯、斜面或曲面，"
             "或是把硬陰影當成物件。STEP 只能當起始塊使用。")

    poly = outline_polygon(carve(photos, masks, h, FINE), photos[0].origin)
    outer = fit_ring(np.array(poly.exterior.coords)[:-1])
    holes = [fit_ring(np.array(r.coords)[:-1]) for r in poly.interiors]
    shapes = [outer] + holes
    (_, _), side, _ = cv2.minAreaRect(ring_points(outer).astype(np.float32))
    area = Polygon(ring_points(outer)).area - sum(Polygon(ring_points(q)).area for q in holes)
    for i, p in enumerate(photos):
        draw_check(p, shapes, height, out / f"check_{i + 1}.jpg")
    top = min(photos, key=lambda p: p.tilt)
    write(out / "rectified.jpg", top.rectify(-10, -10, L.WORK_W * scale[0] + 20, L.WORK_H * scale[1] + 20, .15))

    res = dict(units="mm", overall=dict(length=max(side), width=min(side), height=height),
               height_source=source, prism_match=match, outline=outer, holes=holes, footprint_area_mm2=area,
               sheet=photos[0].sheet, print_scale=list(scale),
               print_scale_confirmed=confirmed, warnings=warnings,
               photos=[dict(file=p.path.name, markers=p.n_markers, marker_error_px=p.rms, tilt_deg=p.tilt,
                            camera_height_mm=None if math.isinf(p.D) else p.D, threshold=p.threshold)
                       for p in photos])
    if height:
        res["volume_mm3"] = export_step(outer, holes, height, out / "object.step")
    res = rounded(res)
    (out / "measurement.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf8")
    # The BOM lets older Windows programs recognise UTF-8
    (out / "description.txt").write_text(describe(res, Path(paths[0]).stem), encoding="utf-8-sig")
    return res


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photos", nargs="+")
    a.add_argument("-o", "--out", help="output folder (default: <first photo>_result)")
    a.add_argument("--height", type=float, help="known object height in mm, e.g. from a caliper")
    a.add_argument("--scan", action="store_true", help="flatbed scan instead of camera photos")
    a.add_argument("--ruler", type=float, nargs=2, metavar=("X", "Y"),
                   help="true length of the printed 0-100 span on the horizontal and vertical rulers")
    a.add_argument("--threshold", type=float, help="object/background contrast cut-off, 0..1")
    a.add_argument("--fill-holes", action="store_true", help="treat holes as surface markings")
    o = a.parse_args()
    if o.height is not None and o.height <= 0:
        a.error("--height must be positive")
    out = o.out or str(Path(o.photos[0]).with_suffix("")) + "_result"
    try:
        r = measure(o.photos, out, o.height, o.scan,
                    o.ruler and (o.ruler[0] / 100, o.ruler[1] / 100), o.threshold, o.fill_holes)
    except ScanError as e:
        sys.exit(f"error: {e}")
    sys.stdout.reconfigure(encoding="utf8")
    print(json.dumps(r, indent=2, ensure_ascii=False))
    print("->", Path(out).resolve(), file=sys.stderr)


if __name__ == "__main__":
    main()
