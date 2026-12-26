<div align="center">

# CV Folder Sorter

**Zero-dependency Python tool to safely sort messy folders and Computer Vision (CV) AI training & retraining datasets — with SHA-256 deduplication, train/val leakage detection, preview-before-apply, copy-only safety, and one-click undo.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(Stdlib%20Only)-16A34A)
![Copy Only](https://img.shields.io/badge/Safety-Copy--Only%20%7C%20Never%20Deletes-0F766E)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-4B5563)
![Tests](https://img.shields.io/badge/Tests-12%20Passed-15803D)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

[Quick Start](#quick-start--installation) • [Screenshots](#screenshots) • [Features](#features) • [CV Dataset Rules](#computer-vision-dataset-rules) • [API Reference](#local-http-api-reference) • [FAQ](#faq)

</div>

---

## What is CV Folder Sorter?

**CV Folder Sorter** is a lightweight, offline-first, local web application built exclusively with the Python 3 standard library. It organizes messy local directories and **Computer Vision model training/retraining datasets** (YOLO, Pascal VOC, LabelMe, COCO, segmentation masks, and model weights) by **project, file type, date (`YYYY-MM`), and dataset split (`train`, `val`, `test`, `retrain`)** — while finding exact duplicates with **SHA-256** and flagging **cross-split data leakage**.

Unlike destructive folder organizers, CV Folder Sorter is strictly **copy-only**, **never modifies original input files**, **never deletes files** (even during deduplication or undo), and **requires a validated dry-run preview** before copying anything.

---

## Screenshots

### 1. Preview Dashboard & Computer Vision QA Summary
Inspect every planned copy, collision rename, CV split count (`train`, `val`, `test`, `retrain`, `unsplit`), cross-split leakage alert, retrain overlap, corrupt/empty image warning, and orphan label **before** copying a single file.

![CV Folder Sorter Preview Dashboard showing folder picker, summary metrics, CV split pills, and planned file actions](docs/screenshots/preview-dashboard.png)

### 2. Leakage / Overlap Filtering & One-Click Undo History
Filter directly to `Leakage / Overlap` to catch exact duplicate images across `train`/`val`/`test` or `retrain` batches (with paired label sidecars kept intact alongside quarantined duplicates), and roll back any run in one click via `output/_undone/<run_id>/`.

![CV Folder Sorter Leakage and Overlap view showing quarantined duplicate pairs and active Run History with one-click Undo](docs/screenshots/leakage-and-undo.png)

---

## Features

| Capability | Description |
| --- | --- |
| **Smart General Sorting** | Sorts files by **project** (whole-token keyword map), **type** (Images, Documents, Spreadsheets, Code, Archives, Audio, Video, Other), and **date** (`YYYY-MM` from modified time). |
| **CV Training & Retraining Splits** | Automatically classifies `train`, `val`, `test`, `retrain` (`hard_neg`, `feedback`, `drift`, `edge_case`, `misclassified`, `correction`, `active_learning`), and `unsplit`. |
| **Image + Label/Mask Pairing** | Keeps matching YOLO `.txt`, Pascal VOC `.xml`, LabelMe `.json`, and `_mask.png`/`_seg.png` files paired with their parent image (including YOLO `images/` + `labels/` sibling folders). |
| **Smart Background Label Handling** | Does **not** falsely quarantine identical empty `.txt` background/negative labels as duplicates — sidecars always follow their paired image. |
| **SHA-256 Duplicate Detection** | Streams files in 64 KB chunks to find byte-identical duplicates across different filenames and folders. |
| **Cross-Split Data Leakage Alerts** | Flags exact duplicates across `train` ↔ `val`/`test` (`cross_split_leakage`) and `retrain` ↔ existing splits (`retrain_overlap`). |
| **Zero-Dependency Image QA** | Magic-byte header checks detect `corrupt_image` and `empty_file` anomalies, plus `unlabeled_image` and `orphan_label` alerts — no OpenCV or Pillow required. |
| **Preview-Before-Apply Guard** | Every apply requires a SHA-256 `preview_token`. If input or output files change after preview, apply is blocked (`409 Conflict`). |
| **Copy-Only & Never Deletes** | Originals are never edited, renamed, moved, or deleted. Duplicates go to `output/duplicates/`, collisions rename to `name (2).ext`, and Undo moves run outputs to `output/_undone/<run_id>/`. |
| **UI Folder Picker + One-Click Launchers** | Defaults to auto-generated sample data, lets you pick any non-overlapping folders via `Browse...` or pasted paths, and includes `run.bat` (Windows) and `run.sh` (macOS/Linux). |

---

## How It Works

```mermaid
flowchart LR
    A["Input Folder (Read-Only)"] --> B["Scan & SHA-256 Hash"]
    B --> C["Classify Project / Type / Date / CV Split"]
    C --> D["Pair Images + Labels / Masks"]
    D --> E["Detect Duplicates & Split Leakage"]
    E --> F["Dry-Run Preview + preview_token"]
    F --> G["User Reviews & Clicks Apply"]
    G --> H["Copy-Only to output/ + JSON Manifest"]
    H --> I["One-Click Undo -> output/_undone/<run_id>/"]
```

---

## Quick Start & Installation

### Requirements
- **Python 3.10+** (verified on Python 3.15.0)
- **No `pip install` needed** — 100% Python standard library.

### Clone the Repository
```bash
git clone https://github.com/Sidtyagi001/cv-folder-sorter.git
cd cv-folder-sorter
```

### Launch on Windows (One Click)
Double-click **`run.bat`**, or run from PowerShell / Command Prompt:
```powershell
.\run.bat
```
It automatically finds `python` (or `py -3`), starts the local server on `http://127.0.0.1:8765`, and opens your default browser.

### Launch on macOS / Linux
Give `run.sh` execute permission once, then launch:
```bash
chmod +x run.sh
./run.sh
```
It detects `python3` (or `python`), starts the local server on `http://127.0.0.1:8765`, and opens your browser.

### Launch Directly with Python (All Platforms)
```bash
python server.py --open-browser
```
Optional flags:
- `--host 127.0.0.1` — Bind interface (defaults to localhost only for safety)
- `--port 8765` — Custom port number (e.g., `python server.py --port 9000 --open-browser`)

---

## Usage Guide

1. **Start with built-in sample data:** On first launch, `server.py` automatically creates 40 realistic sample files inside `sample_data/messy_input/` (general documents plus `pcb_defect`, `warehouse_ppe`, and `retail_shelf` CV training/retraining datasets with leakage, duplicates, orphan labels, corrupt/empty images, and filename collisions).
2. **Or switch to your own folders:**
   - Click **Browse...** next to **Input (read-only)** and **Output (copy-only)** to use your OS native folder picker (PowerShell dialog on Windows, Finder on macOS, `tkinter` fallback on Linux), **or** paste paths directly.
   - Click **Load Folders**. (The status badge changes from `Sample Data` to `Custom Folder`.)
   - Click **Use Sample Data** anytime to switch back.
3. **Click Preview Changes:** Review summary cards, CV split counts, leakage/overlap alerts, and QA flags. Use filter pills (`All`, `Sort`, `Duplicates`, `Leakage / Overlap`, `CV Warnings`, `Retrain Split`) to inspect specific subsets.
4. **Click Apply Previewed Plan:** Copies files safely into the output directory (never overwriting existing files, never modifying originals) and records a manifest under `<output>/_history/<run_id>.json`.
5. **One-Click Undo:** Click **Undo Run** under **Run History** to move all files created by that specific run into `<output>/_undone/<run_id>/` without deleting anything or affecting other runs.

---

## Output Folder Layout

```text
<output>/
├── sorted/
│   ├── <Project>/
│   │   ├── CV/
│   │   │   ├── train/
│   │   │   │   └── YYYY-MM/
│   │   │   │       ├── images/
│   │   │   │       ├── labels/
│   │   │   │       └── masks/
│   │   │   ├── val/
│   │   │   ├── test/
│   │   │   ├── retrain/
│   │   │   │   └── YYYY-MM/
│   │   │   │       ├── images/
│   │   │   │       ├── labels/
│   │   │   │       └── videos/
│   │   │   └── unsplit/
│   │   │       └── YYYY-MM/
│   │   │           ├── manifests/     # data.yaml, classes.txt, COCO JSON
│   │   │           └── models/        # .pt, .pth, .onnx, .tflite, .safetensors
│   │   ├── Documents/YYYY-MM/
│   │   ├── Spreadsheets/YYYY-MM/
│   │   ├── Code/YYYY-MM/
│   │   ├── Archives/YYYY-MM/
│   │   ├── Audio/YYYY-MM/
│   │   ├── Videos/YYYY-MM/
│   │   └── Other/YYYY-MM/
├── duplicates/
│   └── <sha256_first_12>/             # Quarantined exact duplicates + paired sidecars
├── _history/
│   └── <run_id>.json                  # Complete audit manifest for each apply & undo
└── _undone/
    └── <run_id>/                      # Files moved here on Undo (zero permanent deletes)
```

---

## Computer Vision Dataset Rules

### Split / Retraining Priority
Canonical splits are kept first during SHA-256 deduplication so leakage is always quarantined from the downstream split:

`train` (0) → `val` (1) → `test` (2) → `retrain` (3) → `unsplit` (4)

- **`retrain`** triggers on phrases (`hard_neg`, `edge_case`, `active_learning`) or whole tokens (`retrain`, `retraining`, `hardneg`, `feedback`, `drift`, `misclassified`, `correction`, `corrected`).
- **`val`** triggers on `val`, `valid`, `validation`.
- **`test`** triggers on `test`, `eval`, `evaluation`.
- **`train`** triggers on `train`, `training`.
- Checked in priority order with `retrain` before `train` so `retrain_batch_01` is never misclassified as `train`.

### Supported CV Formats
- **Images:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`, `.gif`
- **Labels / Sidecars:** YOLO `.txt`, Pascal VOC `.xml`, LabelMe `.json`
- **Segmentation Masks:** `*_mask.*`, `*-mask.*`, `*.mask.*`, `*_seg.*`, `*-seg.*`
- **Dataset Manifests:** `data.yaml`, `data.yml`, `dataset.yaml`, `dataset.yml`, `classes.txt`, `labels.txt`, `annotations.json`, `instances.json`, `*.coco.json`, and COCO-schema JSON (`images` + `annotations` keys)
- **Model Weights:** `.pt`, `.pth`, `.onnx`, `.engine`, `.tflite`, `.ckpt`, `.safetensors`, `.h5`, `.pb`
- **Source Videos:** `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`

### Project Keyword Matching
Default whole-token project rules live in `DEFAULT_PROJECT_KEYWORDS` inside `sorter.py`:
- `pcb_defect` — `pcb`, `solder`, `circuit`, `board`
- `warehouse_ppe` — `ppe`, `helmet`, `hardhat`, `vest`, `warehouse`
- `retail_shelf` — `shelf`, `retail`, `aisle`, `sku`
- `acme_ops` — `acme`, `invoice`, `q1`, `q2`, `q3`, `q4`, `budget`
- `onboarding` — `onboarding`, `handbook`, `welcome`
- Anything unmatched falls back safely to `Unassigned`.

---

## Local HTTP API Reference

The local server binds to `127.0.0.1` and accepts/returns JSON (`application/json`, max 64 KB request body).

| Method & Endpoint | Request Body | Response / Behavior |
| --- | --- | --- |
| `GET /` | — | Serves `static/index.html` local web UI. |
| `GET /api/status` | — | Active/default paths, `using_sample_data`, run counts, safety flags. |
| `GET /api/history` | — | `{ "runs": [...] }` saved manifests newest-first. |
| `POST /api/set-directories` | `{"source_dir": "...", "output_dir": "..."}` | Validates non-overlap & switches active folders. Returns `400` on invalid/overlapping paths. |
| `POST /api/browse-directory` | `{"kind": "input" \| "output"}` | Opens OS-native folder picker in a subprocess. Returns `{"path": "..." \| null, "cancelled": bool}`. |
| `POST /api/preview` | `{}` | Read-only scan returning `preview_token`, `summary`, `items`, and `skipped`. |
| `POST /api/apply` | `{"preview_token": "..."}` | Validates token against current disk state, copies files, writes manifest. `400` if missing, `409` if stale. |
| `POST /api/undo` | `{"run_id": "..."}` | Moves created outputs of that run into `_undone/<run_id>/`. `400` if invalid or already undone. |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

The automated test suite (**12 tests**) verifies:
- General project, type, and `YYYY-MM` date classification
- CV split (`train`, `val`, `test`, `retrain`), role, manifest, and model classification
- Image + sidecar label/mask pairing and identical empty background `.txt` handling
- Unlabeled image, orphan label, corrupt image, and empty file QA warnings
- Exact SHA-256 deduplication, cross-split leakage, and retrain overlap alerts
- Collision-safe renaming for both general files and paired CV images/labels
- Preview-before-apply token guard and stale-preview rejection
- Byte-for-byte + mtime immutability snapshot of the original input tree before preview, after apply, and after undo
- Double-apply isolation, double-undo rejection, path traversal/overlap rejection, and per-file copy error resilience
- End-to-end HTTP server API tests including directory switching and mocked native folder picker

---

## Safety Guarantees & Known Limits

- **No delete calls anywhere:** The engine intentionally contains zero `unlink`, `os.remove`, `rmdir`, or `shutil.rmtree` calls.
- **Empty folders after Undo:** Because no `rmdir` calls are executed, empty subdirectories inside `output/sorted/` or `output/duplicates/` remain after undoing a run.
- **Exact-hash duplicates only:** SHA-256 catches byte-identical copies only — resized, re-encoded, cropped, or augmented near-duplicates are not detected.
- **Filename & token heuristics:** Project and CV split classification use whole-token path/filename matching; ambiguous files fall back to `Unassigned` / `unsplit`.
- **Modified-time dates:** `YYYY-MM` buckets come from filesystem `mtime` rather than EXIF capture metadata.
- **Basic header integrity check:** Checks image magic bytes only (no full pixel decode or bounding-box coordinate bounds verification).
- **Content-sniffing cap:** Unattached `.txt`/`.xml`/`.json` files larger than 5 MB skip content inspection and fall back to extension classification.
- **Native folder picker:** Uses PowerShell on Windows, AppleScript (`osascript`) on macOS, and a `tkinter` subprocess fallback on Linux; if unavailable in a headless environment, type or paste paths directly.
- **Single-user local server:** Designed for local `127.0.0.1` workflows without authentication or streaming progress bars for multi-GB datasets.

---

## FAQ

### Does CV Folder Sorter modify or delete my original dataset?
No. Every run is strictly **copy-only** (`shutil.copy2`) into a separate output directory. Overlapping input and output directories are rejected, duplicates are quarantined in `output/duplicates/`, and Undo moves output files to `output/_undone/<run_id>/`.

### How does CV Folder Sorter detect train/val data leakage?
It hashes every file with chunked **SHA-256** and orders canonical splits first (`train` → `val` → `test` → `retrain` → `unsplit`). If an exact copy of a `train` image appears inside `val` or `test`, it flags `cross_split_leakage`; if it appears inside a `retrain` batch, it flags `retrain_overlap`.

### Why aren't identical empty YOLO `.txt` background label files quarantined as duplicates?
In object detection datasets, negative/background images legitimately share identical 0-byte `.txt` files. CV Folder Sorter pairs sidecars with their parent image first so identical background labels stay sorted alongside their own images instead of breaking dataset loaders.

### Can I use CV Folder Sorter with YOLOv8, Pascal VOC, LabelMe, and COCO datasets?
Yes. It recognizes YOLO `.txt` boxes and `data.yaml`/`classes.txt`, Pascal VOC `.xml`, LabelMe `.json`, COCO `annotations.json` manifests, segmentation masks (`_mask.png`, `_seg.png`), and common model weights (`.pt`, `.pth`, `.onnx`, `.engine`, `.tflite`, `.safetensors`).

### How do I undo a sorting run?
Open **Run History & One-Click Undo** in the web UI and click **Undo Run** next to the run ID. Every file copied by that run is moved to `<output>/_undone/<run_id>/`, leaving other runs and your original input folder completely untouched.

---

## Suggested GitHub Topics
`computer-vision` · `dataset-curation` · `yolo` · `data-leakage` · `deduplication` · `sha256` · `folder-organizer` · `model-retraining` · `machine-learning` · `python` · `zero-dependencies` · `copy-only`

## Project Structure

```text
cv-folder-sorter/
├── sorter.py              # Core sorting, CV pairing, SHA-256, preview, apply & undo engine
├── server.py              # Local stdlib HTTP server + native folder picker
├── sample_data.py         # Generator for messy general + CV sample dataset
├── static/
│   └── index.html         # Zero-dependency single-page local web UI
├── tests/
│   └── test_sorter.py     # 12 unit & end-to-end HTTP tests
├── docs/
│   └── screenshots/       # Real UI screenshots for documentation
├── run.bat                # Windows one-click launcher
├── run.sh                 # macOS / Linux launcher (LF line endings)
├── .gitignore
├── LICENSE                # MIT License
└── README.md
```

## License

Released under the [MIT License](LICENSE). Built by [@Sidtyagi001](https://github.com/Sidtyagi001).
