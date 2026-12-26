"""Generate realistic messy sample data (general + CV training/retraining)."""

from __future__ import annotations

import json
import os
import struct
import zlib
from datetime import datetime
from pathlib import Path


def _make_png(rgb: tuple[int, int, int], width: int = 8, height: int = 8) -> bytes:
    """Create a valid minimal RGB PNG using Python stdlib only."""
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes([r, g, b]) * width for _ in range(height))

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _make_jpeg_stub(seed: bytes) -> bytes:
    """Create minimal JPEG-header mock bytes distinct per seed."""
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + seed + b"\xff\xd9"


def _write_file(path: Path, data: bytes | str, ymd: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    ts = datetime(ymd[0], ymd[1], ymd[2], 12, 0, 0).timestamp()
    os.utime(path, (ts, ts))


def generate_sample_dataset(target_dir: Path) -> Path:
    """Populate target_dir with sample messy files if it does not already exist."""
    root = Path(target_dir)
    if root.exists() and any(root.iterdir()):
        return root
    root.mkdir(parents=True, exist_ok=True)

    # Distinct minimal valid images
    pcb_img_1 = _make_png((20, 120, 60))
    pcb_img_2 = _make_png((25, 130, 80))
    pcb_bg_1 = _make_png((40, 40, 45))
    pcb_bg_2 = _make_png((55, 55, 60))
    pcb_hard_neg = _make_png((180, 90, 20))
    ppe_train_1 = _make_jpeg_stub(b"warehouse-helmet-001")
    ppe_train_2 = _make_jpeg_stub(b"warehouse-vest-002")
    ppe_test_1 = _make_jpeg_stub(b"warehouse-eval-003")
    ppe_drift = _make_jpeg_stub(b"warehouse-glare-drift-004")
    shelf_img_1 = _make_png((200, 210, 220))
    shelf_img_unlabeled = _make_png((210, 180, 180))

    # --- PCB Defect CV dataset (YOLO + masks + leakage + background empty labels) ---
    _write_file(root / "pcb_drop/train/images/pcb_001.png", pcb_img_1, (2026, 9, 10))
    _write_file(
        root / "pcb_drop/train/labels/pcb_001.txt",
        "0 0.5000 0.5000 0.2500 0.2500\n",
        (2026, 9, 10),
    )
    _write_file(root / "pcb_drop/train/masks/pcb_001_mask.png", _make_png((255, 255, 255)), (2026, 9, 10))

    _write_file(root / "pcb_drop/train/images/pcb_002.png", pcb_img_2, (2026, 9, 14))
    _write_file(
        root / "pcb_drop/train/labels/pcb_002.txt",
        "1 0.3000 0.4000 0.1200 0.1800\n",
        (2026, 9, 14),
    )

    # Two distinct background images sharing IDENTICAL empty .txt label files (must NOT break pairs!)
    _write_file(root / "pcb_drop/train/pcb_bg_01.png", pcb_bg_1, (2026, 10, 2))
    _write_file(root / "pcb_drop/train/pcb_bg_01.txt", "", (2026, 10, 2))
    _write_file(root / "pcb_drop/train/pcb_bg_02.png", pcb_bg_2, (2026, 10, 3))
    _write_file(root / "pcb_drop/train/pcb_bg_02.txt", "", (2026, 10, 3))

    # Cross-split leakage: exact copy of pcb_001.png sitting inside val/!
    _write_file(root / "pcb_drop/val/pcb_001_val_copy.png", pcb_img_1, (2026, 10, 12))
    _write_file(
        root / "pcb_drop/val/pcb_001_val_copy.txt",
        "0 0.5000 0.5000 0.2500 0.2500\n",
        (2026, 10, 12),
    )

    # Retraining batch: one fresh hard negative + one duplicate overlapping train/!
    _write_file(root / "pcb_retrain_hard_neg/pcb_hn_01.png", pcb_hard_neg, (2026, 12, 5))
    _write_file(
        root / "pcb_retrain_hard_neg/pcb_hn_01.txt",
        "0 0.6100 0.4200 0.1500 0.2000\n",
        (2026, 12, 5),
    )
    _write_file(root / "pcb_retrain_feedback/pcb_feedback_dup.png", pcb_img_2, (2026, 12, 6))

    # Dataset manifest + model checkpoint + orphan label + corrupt image
    _write_file(
        root / "pcb_drop/data.yaml",
        "path: .\ntrain: train/images\nval: val/images\nnames:\n  0: solder_bridge\n  1: missing_pin\n",
        (2026, 9, 9),
    )
    _write_file(root / "pcb_drop/classes.txt", "solder_bridge\nmissing_pin\n", (2026, 9, 9))
    _write_file(root / "pcb_drop/models/pcb_yolo_best.pt", b"MOCK_PT_WEIGHTS_PCB_V1", (2026, 11, 1))
    _write_file(
        root / "pcb_drop/misc_labels/pcb_orphan_999.txt",
        "0 0.2000 0.2000 0.1000 0.1000\n",
        (2026, 10, 20),
    )
    _write_file(root / "pcb_drop/train/pcb_corrupt_009.png", b"NOT_A_REAL_PNG", (2026, 10, 21))
    _write_file(root / "pcb_drop/train/pcb_empty_010.jpg", b"", (2026, 10, 22))

    # --- Warehouse PPE CV dataset (Pascal VOC XML + same-split duplicate + retrain drift + video) ---
    _write_file(root / "warehouse_ppe/train/ppe_001.jpg", ppe_train_1, (2026, 8, 18))
    _write_file(
        root / "warehouse_ppe/train/ppe_001.xml",
        "<annotation><filename>ppe_001.jpg</filename><object><name>helmet</name>"
        "<bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object></annotation>",
        (2026, 8, 18),
    )
    # Same-split exact duplicate with different filename
    _write_file(root / "warehouse_ppe/train/ppe_001_backup.jpg", ppe_train_1, (2026, 8, 19))
    _write_file(root / "warehouse_ppe/train/ppe_002.jpg", ppe_train_2, (2026, 8, 20))
    _write_file(root / "warehouse_ppe/eval/ppe_eval_01.jpg", ppe_test_1, (2026, 9, 25))
    _write_file(root / "warehouse_ppe/retrain_drift/ppe_drift_01.jpg", ppe_drift, (2026, 12, 11))
    _write_file(root / "warehouse_ppe/retrain_drift/ppe_clip_01.mp4", b"MOCK_MP4_STREAM_DATA", (2026, 12, 11))
    _write_file(root / "warehouse_ppe/ppe_detector.onnx", b"MOCK_ONNX_MODEL_V2", (2026, 12, 12))

    # --- Retail Shelf CV dataset (LabelMe JSON + COCO manifest + unlabeled image) ---
    _write_file(root / "retail_misc/shelf_001.png", shelf_img_1, (2026, 11, 8))
    _write_file(
        root / "retail_misc/shelf_001.json",
        json.dumps(
            {
                "version": "5.0.0",
                "shapes": [{"label": "out_of_stock", "points": [[1, 1], [5, 5]]}],
                "imagePath": "shelf_001.png",
            }
        ),
        (2026, 11, 8),
    )
    _write_file(root / "retail_misc/shelf_002_unlabeled.png", shelf_img_unlabeled, (2026, 11, 9))
    _write_file(
        root / "retail_misc/annotations.json",
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "shelf_001.png"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1}],
                "categories": [{"id": 1, "name": "out_of_stock"}],
            }
        ),
        (2026, 11, 9),
    )

    # --- General messy files + filename collision across folders + unknown extension ---
    _write_file(root / "downloads/acme_q4_budget.xlsx", b"MOCK_XLSX_Q4", (2026, 10, 1))
    _write_file(root / "downloads/acme_invoice_2026.pdf", b"%PDF-1.4 MOCK INVOICE", (2026, 10, 5))
    _write_file(root / "downloads/onboarding_notes.md", "# Welcome\nSetup checklist.\n", (2026, 7, 15))
    _write_file(root / "downloads/folder_a/notes.txt", "first general note\n", (2026, 10, 15))
    _write_file(root / "downloads/folder_b/notes.txt", "second different general note\n", (2026, 10, 16))
    _write_file(root / "downloads/train_script.py", "print('train placeholder')\n", (2026, 11, 20))
    _write_file(root / "downloads/raw_export.zip", b"PK\x03\x04MOCKZIP", (2026, 11, 22))
    _write_file(root / "downloads/mystery_sensor.xyzbin", b"\x00\x01\x02\x03UNKNOWN", (2026, 12, 1))

    return root


if __name__ == "__main__":
    dest = Path(__file__).parent / "sample_data" / "messy_input"
    generate_sample_dataset(dest)
    print(f"Sample dataset ready at: {dest}")
