#!/usr/bin/env python3
"""bondscan: read serial numbers and issue dates off paper savings bonds with a webcam.

Everything runs locally. Only the two boxes you draw are OCR'd and saved.

  .venv/bin/python bondscan.py scan          # scan (first run asks you to draw the boxes)
  .venv/bin/python bondscan.py scan --setup  # redraw the boxes
  .venv/bin/python bondscan.py report        # rebuild review.html / bond_list.html

Keys in the scan window:
  SPACE  force a read      m  type one in by hand (in the terminal)
  u      undo last         q  quit and write reports
"""
import argparse
import csv
import functools
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

FIELDS = ["n", "serial", "issue_date", "image", "date_image"]
MONTHS = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
]

MOTION_LEVEL = 1.0    # mean pixel change between frames that counts as movement
STILL_FRAMES = 12     # quiet frames required before reading
CHANGE_LEVEL = 4.0    # how different the boxes must look from the last read
VOTE_FRAMES = 5       # frames that vote on each bond
MIN_SHARE = 0.6       # share of frames that must agree on a reading
ERROR_SECONDS = 1.0   # how long a read error stays on screen despite movement


# ---------------------------------------------------------------- OCR

@functools.cache
def rapid():
    return RapidOCR()    # loads its models once, on first use


def ocr(crop, detect):
    """Read one crop. detect=True first locates the text, ignoring boxes and rules around it."""
    pad = 30 if detect else 10
    img = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    result, _ = rapid()(img, use_det=detect, use_cls=False, use_rec=True)
    # with detection each item is (box, text, score); without it, (text, score)
    return " ".join(item[1 if detect else 0] for item in result or []).upper()


def parse_serial(text):
    """Denomination letter + digits + EE, e.g. C123456789EE."""
    s = re.sub(r"[^A-Z0-9]", "", text.upper())
    m = re.search(r"([LKCRDMVXQ])([0-9OIZSB]{6,10})EE", s)
    if not m:
        return None
    digits = m.group(2).translate(str.maketrans("OIZSB", "01258"))
    return f"{m.group(1)}{digits}EE"


def parse_date(text):
    """Accepts 'JUN 1998', '06 1998', '06/1998'. Returns MM/YYYY."""
    t = text.upper()
    m = re.search(r"(" + "|".join(MONTHS) + r")[A-Z]*\W*((?:19|20)\d\d)", t)
    if m:
        month, year = MONTHS.index(m.group(1)) + 1, int(m.group(2))
    else:
        m = re.search(r"(?<!\d)(0?[1-9]|1[0-2])\W+((?:19|20)\d\d)", t)
        if not m:
            return None
        month, year = int(m.group(1)), int(m.group(2))
    return f"{month:02d}/{year}" if 1980 <= year <= 2012 else None


def vote(crops, parser, detect):
    hits = Counter(v for v in (parser(ocr(c, detect)) for c in crops) if v)
    if not hits:
        return None
    value, count = hits.most_common(1)[0]
    return value if count / len(crops) >= MIN_SHARE else None


def read_serial(crops):
    return vote(crops, parse_serial, detect=False)


def read_date(crops):
    return vote(crops, parse_date, detect=True)


# ---------------------------------------------------------------- storage

def load(out):
    path = out / "bonds.csv"
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(out, rows):
    tmp = out / "bonds.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out / "bonds.csv")   # atomic: a crash never loses earlier scans


def report(out):
    rows = load(out)
    e = html.escape
    style = ("<style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse}"
             "td,th{border:1px solid #999;padding:3px 10px}img{height:42px}"
             ".s{font:20px monospace}.bad{background:#fdd}thead{display:table-header-group}"
             "tr{break-inside:avoid}</style>")

    def pic(name):
        return f"<img src='crops/{e(name)}'>" if name else "(typed)"

    review = "".join(
        f"<tr class='{'' if r['issue_date'] else 'bad'}'><td>{i}</td><td>{pic(r['image'])}</td>"
        f"<td class=s>{e(r['serial'])}</td><td>{pic(r['date_image'])}</td>"
        f"<td class=s>{e(r['issue_date']) or 'MISSING'}</td></tr>"
        for i, r in enumerate(rows, 1))
    (out / "review.html").write_text(
        f"<meta charset=utf-8>{style}<h2>Proofread: {len(rows)} bonds</h2><table>"
        "<tr><th>#</th><th>Photo</th><th>Serial read</th><th>Photo</th><th>Date read</th></tr>"
        f"{review}</table>")

    listing = "".join(
        f"<tr><td>{i}</td><td>{e(r['issue_date'])}</td><td class=s>{e(r['serial'])}</td></tr>"
        for i, r in enumerate(rows, 1))
    (out / "bond_list.html").write_text(
        f"<meta charset=utf-8>{style}<h3>List of savings bonds ({len(rows)} total)</h3>"
        "<p>Name: ______________________ &nbsp; Attached to FS Form: ________</p>"
        "<table><thead><tr><th>#</th><th>Issue date</th><th>Serial number</th></tr></thead>"
        f"{listing}</table>")
    print(f"{len(rows)} bonds -> {out}/bonds.csv, review.html, bond_list.html")


# ---------------------------------------------------------------- camera

def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {index}. Try --camera 1, or: v4l2-ctl --list-devices")
    return cap


def grab(cap):
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera read failed")
    return frame


def crop(frame, box):
    x, y, w, h = box
    return frame[y:y + h, x:x + w].copy()


def motion_image(frame):
    """Small, smoothed grayscale copy, so sensor noise doesn't look like movement."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)


def thumb(frame, boxes):
    parts = [cv2.resize(cv2.cvtColor(crop(frame, b), cv2.COLOR_BGR2GRAY), (160, 32))
             for b in boxes]
    return np.vstack(parts).astype(np.float32)


def setup(cap, cfg_path):
    print("Place a bond in position. Press SPACE in the window to freeze the picture.")
    while True:
        frame = grab(cap)
        cv2.imshow("bondscan", frame)
        if cv2.waitKey(30) == ord(" "):
            break
    boxes = {}
    for key, label in (("serial", "SERIAL NUMBER (lower right)"),
                       ("date", "ISSUE DATE (upper right)")):
        print(f"Drag a box around the {label}, with some margin, then press ENTER.")
        box = cv2.selectROI("bondscan", frame, showCrosshair=False)
        if not box[2] or not box[3]:
            sys.exit("Empty box; run again with --setup")
        boxes[key] = [int(v) for v in box]
    boxes["size"] = [frame.shape[1], frame.shape[0]]
    cfg_path.write_text(json.dumps(boxes))
    return boxes


def add(out, rows, serial, date, serial_img=None, date_img=None):
    if any(r["serial"] == serial for r in rows):
        print(f"  already recorded: {serial}")
        return False
    n = max((int(r["n"]) for r in rows), default=0) + 1
    names = ["", ""]
    for i, (suffix, img) in enumerate((("serial", serial_img), ("date", date_img))):
        if img is not None:
            names[i] = f"{n:04d}_{suffix}.png"
            cv2.imwrite(str(out / "crops" / names[i]), img)
    rows.append(dict(zip(FIELDS, [n, serial, date or "", *names])))
    save(out, rows)
    flag = "" if date else "  (date not read - fix in bonds.csv)"
    print(f"\a[{len(rows):3d}] {serial}  {date or '??/????'}{flag}")
    return True


def scan(args, out):
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cap = open_camera(args.camera, args.width, args.height)
    for _ in range(30):          # let exposure settle
        grab(cap)
    cfg_path = out / "boxes.json"
    cfg = None
    if cfg_path.exists() and not args.setup:
        cfg = json.loads(cfg_path.read_text())
        frame = grab(cap)
        if cfg["size"] != [frame.shape[1], frame.shape[0]]:
            cfg = None
    cfg = cfg or setup(cap, cfg_path)
    boxes = [cfg["serial"], cfg["date"]]

    rows = load(out)
    previous, still, last_read, armed = None, 0, None, True
    status, color = "slide in a bond", (0, 255, 255)
    error_until = 0.0

    while True:
        frame = grab(cap)
        small = motion_image(frame)
        motion = 0 if previous is None else float(np.mean(np.abs(small - previous)))
        previous = small

        if motion > MOTION_LEVEL:
            still, armed = 0, True
            if time.monotonic() >= error_until:   # keep a red error readable
                status, color = "moving...", (0, 255, 255)
        else:
            still += 1

        key = cv2.waitKey(1) & 0xFF
        forced = key == ord(" ")
        changed = last_read is None or np.mean(np.abs(thumb(frame, boxes) - last_read)) > CHANGE_LEVEL

        if forced or (armed and still >= STILL_FRAMES and changed):
            armed = False
            frames = [frame] + [grab(cap) for _ in range(VOTE_FRAMES - 1)]
            s_crops = [crop(f, boxes[0]) for f in frames]
            serial = read_serial(s_crops)
            if serial:
                d_crops = [crop(f, boxes[1]) for f in frames]
                new = add(out, rows, serial, read_date(d_crops), s_crops[0], d_crops[0])
                status, color = (f"OK {serial} - next" if new else f"DUPLICATE {serial}",
                                 (0, 255, 0) if new else (0, 165, 255))
                last_read = thumb(frame, boxes)
            else:
                status, color = "NOT READ - nudge the bond or press m", (0, 0, 255)
                error_until = time.monotonic() + ERROR_SECONDS
        elif key == ord("m"):
            note = frame.copy()
            cv2.putText(note, "TYPE THE SERIAL IN THE TERMINAL", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("bondscan", note)
            cv2.waitKey(1)       # draw it before input() blocks
            serial = parse_serial(input("Serial (like C123456789EE): "))
            if serial:
                add(out, rows, serial, parse_date(input("Issue date (MM/YYYY): ")))
            else:
                print("  not a valid EE serial, nothing recorded")
        elif key == ord("u") and rows:
            gone = rows.pop()
            save(out, rows)
            last_read = None
            status, color = f"removed {gone['serial']}", (0, 165, 255)
            print(f"  removed {gone['serial']}")
        elif key == ord("q"):
            break

        view = frame.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        cv2.putText(view, f"{len(rows)} bonds | {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("bondscan", view)

    cap.release()
    cv2.destroyAllWindows()
    report(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["scan", "report"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--out", default="bond_scans")
    p.add_argument("--setup", action="store_true", help="redraw the boxes")
    args = p.parse_args()
    out = Path(args.out)
    if args.command == "scan":
        scan(args, out)
    else:
        report(out)


if __name__ == "__main__":
    main()
