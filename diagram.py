"""Draws the 'Roaming connectivity decision guide' diagram as a PNG (used when the image file is not shipped)."""
import io
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

NAVY, BLUE, FILL, TEXT = (20, 40, 90), (44, 95, 161), (234, 242, 251), (20, 40, 90)

BOXES = {  # name: (x1, y1, x2, y2, [lines], index of first non-bold line)
    "start": (350, 180, 850, 270, ["Mobile internet not working"], 1),
    "check": (350, 320, 850, 420, ["Check mobile data and", "data roaming settings"], 1),
    "reg": (350, 475, 850, 575, ["Does the phone show", "a registered network?"], 1),
    "l1": (25, 475, 255, 575, ["Select approved", "partner manually"], 1),
    "l2": (25, 660, 255, 785, ["If still no service:", "record NET-01", "and escalate"], 1),
    "r1": (945, 475, 1175, 575, ["Check remaining", "data allowance"], 1),
    "r2": (945, 660, 1175, 785, ["If data remains:", "check approved", "APN settings"], 1),
    "r3": (830, 840, 1175, 955, ["If still failing:", "record DATA-02", "and escalate"], 1),
}
ARROWS = [((600, 270), (600, 320)), ((600, 420), (600, 475)), ((350, 525), (255, 525)),
          ((850, 525), (945, 525)), ((140, 575), (140, 660)), ((1060, 575), (1060, 660)),
          ((1060, 785), (1060, 840))]


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _text(d, xy, s, size, color, bold=False, anchor="mm"):
    f = _font(size)
    d.text(xy, s, font=f, fill=color, anchor=anchor, stroke_width=1 if bold else 0, stroke_fill=color)


def _arrow(d, a, b):
    d.line([a, b], fill=BLUE, width=4)
    (x1, y1), (x2, y2) = a, b
    if x1 == x2:
        s = 1 if y2 > y1 else -1
        pts = [(x2, y2), (x2 - 8, y2 - 14 * s), (x2 + 8, y2 - 14 * s)]
    else:
        s = 1 if x2 > x1 else -1
        pts = [(x2, y2), (x2 - 14 * s, y2 - 8), (x2 - 14 * s, y2 + 8)]
    d.polygon(pts, fill=BLUE)


@lru_cache(maxsize=1)
def diagram_png() -> bytes:
    img = Image.new("RGB", (1200, 1050), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1200, 105], fill=NAVY)
    _text(d, (35, 52), "Roaming connectivity decision guide", 34, "white", bold=True, anchor="lm")
    _text(d, (35, 135), "JazzWorld training | Fictional support flow | Read the arrows in order", 21, TEXT, anchor="lm")
    for a, b in ARROWS:
        _arrow(d, a, b)
    _text(d, (298, 494), "NO", 19, TEXT, bold=True)
    _text(d, (893, 494), "YES", 19, TEXT, bold=True)
    for x1, y1, x2, y2, lines, nb in BOXES.values():
        d.rounded_rectangle([x1, y1, x2, y2], radius=14, fill=FILL, outline=BLUE, width=3)
        cy, step = (y1 + y2) / 2, 33
        top = cy - step * (len(lines) - 1) / 2
        for i, line in enumerate(lines):
            _text(d, ((x1 + x2) / 2, top + i * step), line, 23, TEXT, bold=i < nb)
    _text(d, (35, 1013), "NET-01 and DATA-02 are fictional training escalation labels.", 20, TEXT, anchor="lm")
    buf = io.BytesIO()
    img.quantize(colors=16).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


if __name__ == "__main__":
    open("diagram_preview.png", "wb").write(diagram_png())
