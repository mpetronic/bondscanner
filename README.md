# bondscan

Read serial numbers and issue dates off paper U.S. Series EE savings bonds with a webcam, and save them to a CSV file.

Typing dozens of serial numbers by hand is slow and error-prone. With bondscan you slide each bond under the camera, wait for the beep and slide in the next one. Everything runs locally: nothing is uploaded.

## Requirements

- Linux (the camera is opened through V4L2)
- Python 3.11
- A webcam. 1920x1080 works well (developed with a Logitech C920)

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install opencv-python numpy rapidocr-onnxruntime
```

## Use

```bash
.venv/bin/python bondscan.py scan
```

On the first run you mark where to read:

1. Place a bond under the camera and press SPACE to freeze the picture.
2. Drag a box around the serial number (lower right), then press ENTER.
3. Drag a box around the issue date (upper right), then press ENTER. Leave some margin, because bonds won't all land in exactly the same spot.

Then slide in one bond at a time. Once the picture is still, bondscan reads it and shows the result in the camera window.

| Key | Action |
|-----|--------|
| SPACE | Force a read |
| `m` | Enter a bond by hand (type in the terminal) |
| `u` | Undo the last bond |
| `q` | Quit and write the reports |

### Options

| Option | Default | Meaning |
|--------|---------|---------|
| `--setup` | off | Redraw the two boxes |
| `--camera N` | `0` | Camera index |
| `--width`, `--height` | `1920`, `1080` | Capture resolution |
| `--out DIR` | `bond_scans` | Output folder |

To rebuild the reports after editing the CSV:

```bash
.venv/bin/python bondscan.py report
```

## Output

Everything goes in the output folder:

| File | Contents |
|------|----------|
| `bonds.csv` | One row per bond: serial number, issue date, image names |
| `review.html` | Each photo next to the value read from it, for proofreading |
| `bond_list.html` | Printable list of issue dates and serial numbers |
| `crops/` | The photos of each serial number and date |
| `boxes.json` | The two boxes you drew |

**Proofread `review.html` against your bonds before relying on the list.** OCR can make mistakes.

## Troubleshooting

- **"Cannot open camera"**: close other programs using the webcam, or try `--camera 1`. `v4l2-ctl --list-devices` shows what's connected.
- **"NOT READ"**: nudge the bond, check that both numbers sit inside their boxes, or redraw them with `--setup`. You can always press `m` and type it in.
- **Stuck on "moving..."**: camera noise is being seen as motion. Raise `MOTION_LEVEL` near the top of `bondscan.py`.

## Privacy

The output folder contains your bond serial numbers and photos. The default `bond_scans/` is listed in `.gitignore`. If you use `--out`, don't commit that folder.

## Disclaimer

This project is not affiliated with or endorsed by the U.S. Department of the Treasury.

## License

[MIT](LICENSE)
