# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["pymupdf", "segno", "opencv-python-headless", "numpy"]
# ///
"""Draw the printable A4SCAN sheets (all vector):  uv run make_sheet.py"""
import cv2
import pymupdf
import segno

import layout as L

MM = 72 / 25.4
BLACK, WHITE, GREY = (0, 0, 0), (1, 1, 1), (.35, .35, .35)
STYLE = {"light": dict(fill=None, grid=(.74, .89, .97)),
         "dark": dict(fill=(.22, .22, .22), grid=(.32, .32, .32))}
LATIN, CJK = pymupdf.Font("helv"), pymupdf.Font("cjk")


def rect(x, y, w, h):
    return pymupdf.Rect(x * MM, y * MM, (x + w) * MM, (y + h) * MM)


def cells(page, x, y, size, grid):
    """Fill the dark cells of a square matrix, as one path so no seams print."""
    n, sh = len(grid), page.new_shape()
    c = size / n
    for r, row in enumerate(grid):
        k = 0
        while k < n:
            if row[k]:
                j = k
                while j < n and row[j]:
                    j += 1
                sh.draw_rect(rect(x + k * c, y + r * c, (j - k) * c, c + (.01 if r < n - 1 else 0)))
                k = j
            else:
                k += 1
    sh.finish(fill=BLACK, color=None, width=0)
    sh.commit()


def text(page, x, y, s, size=7, color=BLACK, align="left", font=None):
    font = font or (LATIN if s.isascii() else CJK)
    w = font.text_length(s, size) / MM
    x -= {"left": 0, "center": w / 2, "right": w}[align]
    tw = pymupdf.TextWriter(page.rect, color=color)
    tw.append((x * MM, y * MM), s, font=font, fontsize=size)
    tw.write_text(page)


def line(page, x0, y0, x1, y1, w=.12, color=BLACK):
    page.draw_line((x0 * MM, y0 * MM), (x1 * MM, y1 * MM), color=color, width=w * MM)


def make(sheet, path):
    st, doc = STYLE[sheet], pymupdf.open()
    p = doc.new_page(width=L.PAGE_W * MM, height=L.PAGE_H * MM)
    X, Y, W, H = L.WORK_X, L.WORK_Y, L.WORK_W, L.WORK_H

    p.draw_rect(rect(X, Y, W, H), color=None, fill=st["fill"], width=0) if st["fill"] else None
    for i in range(10, int(W), 10):
        line(p, X + i, Y, X + i, Y + H, .15, st["grid"])
    for i in range(10, int(H), 10):
        line(p, X, Y + i, X + W, Y + i, .15, st["grid"])
    p.draw_rect(rect(X, Y, W, H), color=BLACK, width=.2 * MM)

    # Rulers on all four sides, ticks outside the work area
    for i in range(int(W) + 1):
        t = 3.2 if i % 10 == 0 else 2.3 if i % 5 == 0 else 1.4
        line(p, X + i, Y - t, X + i, Y)
        line(p, X + i, Y + H, X + i, Y + H + t)
        if i % 10 == 0:
            # the last label would crowd the QR code's quiet zone if centred
            text(p, X + i, Y - 4, str(i), 6.5, align="right" if i == W else "center")
            text(p, X + i, Y + H + 5.6, str(i), 6.5, align="center")
    for i in range(int(H) + 1):
        t = 3.2 if i % 10 == 0 else 2.3 if i % 5 == 0 else 1.4
        line(p, X - t, Y + i, X, Y + i)
        line(p, X + W, Y + i, X + W + t, Y + i)
        if i % 10 == 0:
            text(p, X - 3.8, Y + i + .8, str(i), 6.5, align="right")
            text(p, X + W + 3.8, Y + i + .8, str(i), 6.5)

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, L.DICT_NAME))
    for k, (cx, cy) in L.markers(sheet).items():
        bits = cv2.aruco.generateImageMarker(d, k, 6) == 0
        cells(p, cx + X - 7, cy + Y - 7, L.MARKER, bits.tolist())

    far_x, far_y = L.PAGE_W - L.EDGE - L.QR, L.PAGE_H - L.EDGE - L.QR
    for name, x, y in (("TL", L.EDGE, L.EDGE), ("TR", far_x, L.EDGE),
                       ("BL", L.EDGE, far_y), ("BR", far_x, far_y)):
        q = segno.make(L.qr_payload(sheet, name), error="l", micro=False)
        cells(p, x, y, L.QR, [[bool(v) for v in row] for row in q.matrix])

    # Footer, between the lower ruler and the lower markers
    fy = Y + H + 8.5
    kind = {"light": "淺色底（深色或彩色物件用）", "dark": "深色底（白色或淺色物件用）"}[sheet]
    text(p, X, fy + 2.2, "A4SCAN v1", 9)
    text(p, X + 18, fy + 2.2, kind, 7)
    text(p, X + W, fy + 2.2, "列印：A4、100%／實際大小，不要「符合頁面」", 7, align="right")
    text(p, X, fy + 5.7, "正上方拍 1 張 + 斜 45 度拍 3 張以上（繞物件），整張紙入鏡，光線均勻，避免硬陰影。", 6.5, GREY)
    text(p, X, fy + 9.2, "AI: corner QR = ArUco marker centres in mm from ruler 0,0 (x right, y down). Detect the "
         "tags, fit a homography, then measure. Do not estimate by eye.", 5.6, GREY)
    p.set_mediabox(p.mediabox)
    doc.set_metadata({"title": f"A4SCAN v1 {sheet}"})
    doc.subset_fonts()
    doc.save(path, garbage=4, deflate=True)
    print(path, "QR version", q.version, "payload", len(L.qr_payload(sheet, "TL")), "bytes")


for s in ("light", "dark"):
    make(s, f"A4SCAN_{s}.pdf")
