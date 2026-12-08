"""
Offline OCR step: reads public/images/tariff_table.png with RapidOCR and saves the table to
knowledge/tariff_ocr.json. The app turns each row into a searchable chunk at startup.

Run locally once (needs:  pip install rapidocr_onnxruntime):
    python scripts/build_knowledge.py
"""
import json, os, re
from rapidocr_onnxruntime import RapidOCR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = re.compile(r"\b(?:RB|LB)-\d+D-\d+(?:GB|MB)(?:-[A-Z]{2})?\b")

ocr = RapidOCR()
def ocr_lines(path):
    result, _ = ocr(path)
    boxes = []
    for box, text, score in (result or []):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        boxes.append({"text": text.strip(), "x": min(xs), "y": sum(ys) / 4, "h": max(ys) - min(ys)})
    boxes.sort(key=lambda b: b["y"])
    lines = []
    for b in boxes:
        if lines and abs(b["y"] - lines[-1][0]["y"]) < 0.5 * b["h"]:
            lines[-1].append(b)
        else:
            lines.append([b])
    return [[b["text"] for b in sorted(l, key=lambda b: b["x"])] for l in lines]

lines = ocr_lines(os.path.join(ROOT, "public", "images", "tariff_table.png"))
h = next(i for i, l in enumerate(lines) if len(l) > 2 and any("code" in c.lower() for c in l))
header, title = lines[h], " ".join(" ".join(l) for l in lines[:h])
rows, notes = [], []
for l in lines[h + 1:]:
    if len(l) == len(header) and CODE.fullmatch(l[0].replace(" ", "")):
        rows.append(dict(zip(header, l)))
    else:
        notes.append(" ".join(l))
out = {"source": "tariff_table.png", "title": title, "header": header, "rows": rows, "notes": " ".join(notes)}
json.dump(out, open(os.path.join(ROOT, "knowledge", "tariff_ocr.json"), "w", encoding="utf-8"), indent=1)
print(f"OCR found {len(rows)} rows:", [list(r.values())[0] for r in rows])
