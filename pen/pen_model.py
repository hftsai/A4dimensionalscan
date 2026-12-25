# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["cadquery"]
# ///
"""Retractable pen, measured from pen/top.jpg + pen/side.jpg.   uv run pen/pen_model.py

X runs along the pen axis from the tip (0). The clip points along +Y. Solid
exterior only: refill, tip bore, spring and inner walls are not visible in the photos.
"""
import math
from datetime import date
from pathlib import Path

import cadquery as cq

# --- measured in the photos (mm) -------------------------------------------
TIP = [(0, 2.7), (.35, 3.2), (1.5, 3.8), (3.0, 4.35), (4.5, 4.9), (6.0, 5.35), (7.5, 5.77), (9.0, 6.16),
       (10.5, 6.5), (12.0, 6.8), (13.5, 7.1), (15.0, 7.37), (16.4, 7.6)]                # x, diameter
GRIP = [(16.4, 7.8), (21.0, 8.2), (25.5, 8.5), (30.0, 8.65), (34.5, 8.85), (39.5, 9.0), (46.0, 9.1)]
BARREL_D = (8.8, 8.6)                 # front, rear
BARREL_END = 140.8
PLUG_D = 6.4
CAP_START, LENGTH = 149.2, 150.7
CLIP_START = 124.3
CLIP_OUT = 8.0                        # axis to outer face of the clip
CLIP_T = 1.4
# --- estimated: only partly visible ------------------------------------------
CLIP_W = 5.0
CAP_D = 7.2
CORNER_R = 3.0


def revolve(st):
    pts = [(st[0][0], 0)] + [(x, d / 2) for x, d in st] + [(st[-1][0], 0)]
    return cq.Workplane("XY").polyline(pts).close().revolve(360, (0, 0, 0), (1, 0, 0))


def build():
    tip, grip = revolve(TIP), revolve(GRIP)
    x0 = GRIP[-1][0]
    barrel = revolve([(x0, BARREL_D[0]), (BARREL_END, BARREL_D[1])]).faces(">X").edges().fillet(.6)
    plug = cq.Workplane("YZ", origin=(BARREL_END, 0, 0)).circle(PLUG_D / 2).extrude(LENGTH - BARREL_END - .5)
    disc = cq.Workplane("YZ", origin=(CAP_START, 0, 0)).circle(CAP_D / 2).extrude(LENGTH - CAP_START)
    disc = disc.faces(">X").edges().fillet(.7)
    # J-shaped clip profile in the X-Y plane, extruded across its width
    o, i, r = CLIP_OUT, CLIP_OUT - CLIP_T, CORNER_R
    k = 1 - math.sqrt(.5)
    clip = (cq.Workplane("XY", origin=(0, 0, -CLIP_W / 2)).moveTo(LENGTH, 0).lineTo(LENGTH, o - r)
            .threePointArc((LENGTH - r * k, o - r * k), (LENGTH - r, o))
            .lineTo(CLIP_START + r, o)
            .threePointArc((CLIP_START + r * k * 1.6, o - r * k * .75), (CLIP_START, i - .4))
            .lineTo(CLIP_START + 1.2, i - .4).lineTo(CLIP_START + r, i)
            .lineTo(CAP_START, i).lineTo(CAP_START, 0).close().extrude(CLIP_W))
    return dict(tip=tip, grip=grip, barrel=barrel, cap_clip=plug.union(disc).union(clip))


def describe(size, volume):
    g0, g1 = GRIP[0], GRIP[-1]
    return f"""物件量測說明：按壓式中性筆（標籤：O.B. #200A 0.5，紅色）
========================================
產生日期：{date.today().isoformat()}
單位：mm

【整體尺寸】
總長：{size[0]:.1f}（±1）
最大寬度（含筆夾）：{size[1]:.1f}
最大直徑（握把後端）：{size[2]:.1f}（±0.3）

【各部位】位置從筆尖算起
1. 筆尖錐段（紅）：0 到 {TIP[-1][0]:.1f}，直徑 {TIP[0][1]:.1f} 漸增到 {TIP[-1][1]:.1f}
2. 握把（深紅）：{g0[0]:.1f} 到 {g1[0]:.1f}，長 {g1[0] - g0[0]:.1f}，直徑 {g0[1]:.1f} 漸增到 {g1[1]:.1f}
3. 筆身（白）：{g1[0]:.1f} 到 {BARREL_END:.1f}，長 {BARREL_END - g1[0]:.1f}，直徑前端 {BARREL_D[0]:.1f}、後端 {BARREL_D[1]:.1f}
4. 尾端按壓件（紅）：{BARREL_END:.1f} 到 {LENGTH:.1f}，露出長度 {LENGTH - BARREL_END:.1f}，直徑 {PLUG_D:.1f}
5. 筆夾（紅）：{CLIP_START:.1f} 到 {LENGTH:.1f}，長 {LENGTH - CLIP_START:.1f}，厚 {CLIP_T:.1f}，外側離筆中心線 {CLIP_OUT:.1f}

【估計值】照片看不清楚，不是量測結果
- 筆夾寬度：{CLIP_W:.1f}
- 尾端圓盤直徑：{CAP_D:.1f}
- 筆夾轉角半徑：{CORNER_R:.1f}
- 筆夾內側形狀：簡化成平板

【未包含】
筆芯、筆尖開孔、彈簧與內部空間。模型是實心的，外形體積 {volume / 1000:.2f} cm³，不能用來推算重量。

【座標系】
與 pen.step 相同：X 沿筆的中心線，筆尖為 0；筆夾朝 +Y。

【可信度】
- 列印比例：已確認，紙上尺規橫向與直向 100 mm 都正確。
- 外形疊回俯視照片吻合；疊回側拍照片，局部最多差約 0.8 mm。
- 誤差範圍為估計，尚未用卡尺核對。
- 來源照片：top.jpg（俯視）、side.jpg（側拍）
"""


if __name__ == "__main__":
    parts = build()
    red, dark, white = cq.Color(.80, 0, .22), cq.Color(.62, .02, .16), cq.Color(.96, .94, .92)
    a = cq.Assembly(name="pen")
    for n, c in (("tip", red), ("grip", dark), ("barrel", white), ("cap_clip", red)):
        assert parts[n].val().isValid(), n
        a.add(parts[n], name=n, color=c)
    out = Path(__file__).with_name("pen.step")
    a.export(str(out))
    b = cq.importers.importStep(str(out))
    bb = b.val().BoundingBox()
    size = bb.xlen, bb.ylen, max(d for _, d in TIP + GRIP)
    out.with_suffix(".txt").write_text(describe(size, b.val().Volume()), encoding="utf-8-sig")
    print(out.name, "solids", b.solids().size(), "size", round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2))
