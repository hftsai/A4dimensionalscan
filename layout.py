"""A4SCAN v1 sheet geometry: the single source of truth for printing and measuring.

World coordinates are millimetres. The origin is the top-left corner of the work
area (where both printed rulers read 0), +x right, +y down the page.
"""
PAGE_W, PAGE_H = 210.0, 297.0
WORK_X, WORK_Y = 35.0, 35.0          # work-area corner, measured from the page corner
WORK_W, WORK_H = 140.0, 210.0
MARKER = 14.0                        # ArUco black square side
QR = 24.0                            # QR side without quiet zone
EDGE = 8.0                           # white margin left for the printer
DICT_NAME = "DICT_4X4_50"
ID_OFFSET = {"light": 0, "dark": 24}  # the id range tells which sheet was used


def _centres_page():
    top, bottom = EDGE + MARKER / 2, PAGE_H - EDGE - MARKER / 2
    left, right = EDGE + MARKER / 2, PAGE_W - EDGE - MARKER / 2
    c = [(53 + 26 * i, top) for i in range(5)]
    c += [(53 + 26 * i, bottom) for i in range(5)]
    c += [(left, 46.5 + 34 * i) for i in range(7)]
    c += [(right, 46.5 + 34 * i) for i in range(7)]
    return c


def markers(sheet):
    """{id: (cx, cy)} in world millimetres."""
    return {ID_OFFSET[sheet] + i: (x - WORK_X, y - WORK_Y)
            for i, (x, y) in enumerate(_centres_page())}


def marker_corners(sheet):
    """{id: four corners}, in OpenCV order TL, TR, BR, BL."""
    h = MARKER / 2
    return {k: [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
            for k, (x, y) in markers(sheet).items()}


def qr_payload(sheet, corner):
    """Everything needed to rebuild the geometry without this repo.

    Upper case and QR's compact alphabet only: fewer, larger modules survive a
    phone photo. Reads as: name+version, sheet, corner, work area in mm, ArUco
    dictionary, marker side, then "first-last:x/y" marker centres in mm from the
    ruler origin, where I counts 0, 1, 2... within that run.
    """
    o, m = ID_OFFSET[sheet], markers(sheet)
    runs = []
    for a, n, axis in ((0, 5, "x"), (5, 5, "x"), (10, 7, "y"), (17, 7, "y")):
        x, y = m[o + a]
        pos = f"{x:g}+26I/{y:g}" if axis == "x" else f"{x:g}/{y:g}+34I"
        runs.append(f"{o + a}-{o + a + n - 1}:{pos}")
    return (f"A4SCAN1 {sheet.upper()} {corner} {WORK_W:g}X{WORK_H:g} "
            f"ARUCO4X4-50 {MARKER:g}MM " + " ".join(runs))
