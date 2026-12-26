"""Core folder-sorting engine with Computer Vision training/retraining support.

Safety guarantees:
- Original input files are NEVER modified, renamed, moved, or deleted.
- Copies only (shutil.copy2) into a separate non-overlapping output directory.
- Never deletes files: duplicates are quarantined in output/duplicates/,
  collisions are renamed, and undo moves run outputs into output/_undone/<run_id>/.
- Always requires a valid preview_token matching the current state before applying.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHUNK_SIZE = 65536
HISTORY_DIR_NAME = "_history"
UNDONE_DIR_NAME = "_undone"
SORTED_DIR_NAME = "sorted"
DUPLICATES_DIR_NAME = "duplicates"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
YOLO_LINE_RE = re.compile(
    r"^\s*\d+\s+(?:0(?:\.\d+)?|1(?:\.0+)?)\s+(?:0(?:\.\d+)?|1(?:\.0+)?)"
    r"\s+(?:0(?:\.\d+)?|1(?:\.0+)?)\s+(?:0(?:\.\d+)?|1(?:\.0+)?)(?:\s.*)?$"
)
TOKEN_SPLIT_RE = re.compile(r"[/\\_\-\.\s]+")

STAGE_PRIORITY = {
    "train": 0,
    "val": 1,
    "test": 2,
    "retrain": 3,
    "unsplit": 4,
}

# Order matters: retrain phrases/tokens are checked before train.
RETRAIN_PHRASES = (
    "hard_neg",
    "hard-neg",
    "edge_case",
    "edge-case",
    "active_learning",
    "active-learning",
)
RETRAIN_TOKENS = {
    "retrain",
    "retraining",
    "hardneg",
    "feedback",
    "drift",
    "misclassified",
    "correction",
    "corrected",
}
VAL_TOKENS = {"val", "valid", "validation"}
TEST_TOKENS = {"test", "eval", "evaluation"}
TRAIN_TOKENS = {"train", "training"}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MODEL_EXTENSIONS = {
    ".pt",
    ".pth",
    ".onnx",
    ".engine",
    ".tflite",
    ".ckpt",
    ".safetensors",
    ".h5",
    ".pb",
}
SIDECAR_EXTENSIONS = {".txt", ".xml", ".json"}
MANIFEST_FILENAMES = {
    "data.yaml",
    "data.yml",
    "dataset.yaml",
    "dataset.yml",
    "classes.txt",
    "labels.txt",
    "annotations.json",
    "instances.json",
    "_annotations.coco.json",
}
MASK_SUFFIXES = ("_mask", "-mask", ".mask", "_seg", "-seg")
IMAGE_DIR_NAMES = {"images", "image", "imgs", "img", "frames"}
LABEL_DIR_NAMES = {"labels", "label", "annotations", "annotation", "anns", "masks", "mask"}

TYPE_EXTENSIONS = {
    "Images": IMAGE_EXTENSIONS,
    "Annotations": {".xml", ".geojson"},
    "Models": MODEL_EXTENSIONS,
    "Videos": VIDEO_EXTENSIONS,
    "Documents": {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf"},
    "Spreadsheets": {".csv", ".tsv", ".xls", ".xlsx"},
    "Code": {".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml", ".sh"},
    "Archives": {".zip", ".tar", ".gz", ".7z"},
    "Audio": {".mp3", ".wav", ".flac", ".m4a"},
}

DEFAULT_PROJECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "pcb_defect": ("pcb", "solder", "circuit", "board"),
    "warehouse_ppe": ("ppe", "helmet", "hardhat", "vest", "warehouse"),
    "retail_shelf": ("shelf", "retail", "aisle", "sku"),
    "acme_ops": ("acme", "invoice", "q1", "q2", "q3", "q4", "budget"),
    "onboarding": ("onboarding", "handbook", "welcome"),
}


class SorterError(Exception):
    """Base error for folder-sorter operations."""


class PreviewRequiredError(SorterError):
    """Raised when apply is attempted without a preview token."""


class StalePreviewError(SorterError):
    """Raised when files changed after the preview was generated."""


class UndoError(SorterError):
    """Raised when an undo request is invalid or already applied."""


@dataclass
class SourceFile:
    rel_path: str
    abs_path: Path
    size: int
    mtime: float
    date_bucket: str
    sha256: str
    project: str
    stage: str | None
    base_type: str
    is_mask: bool = False
    image_stem: str | None = None
    cv_role: str | None = None
    paired_with: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PlannedItem:
    rel_path: str
    action: str  # "sort", "duplicate", "duplicate_pair"
    destination_rel: str
    project: str
    category: str
    date_bucket: str
    sha256: str
    size: int
    cv_stage: str | None = None
    cv_role: str | None = None
    paired_with: str | None = None
    duplicate_of: str | None = None
    leakage_type: str | None = None  # "same_split", "cross_split_leakage", "retrain_overlap"
    leakage_detail: str | None = None
    renamed_for_collision: bool = False
    warnings: list[str] = field(default_factory=list)


def validate_directories(source_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Ensure source exists and source/output directories do not overlap."""
    src = Path(source_dir).resolve()
    out = Path(output_dir).resolve()

    if not src.exists():
        raise SorterError(f"Input folder does not exist: {src}")
    if not src.is_dir():
        raise SorterError(f"Input path is not a folder: {src}")
    if src == out:
        raise SorterError("Output folder must be different from the input folder.")
    if _is_within(out, src):
        raise SorterError("Output folder cannot be inside the input folder.")
    if _is_within(src, out):
        raise SorterError("Input folder cannot be inside the output folder.")
    return src, out


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def check_image_integrity(path: Path, size: int) -> list[str]:
    """Lightweight stdlib magic-byte check for common CV image formats."""
    if size == 0:
        return ["empty_file"]
    ext = path.suffix.lower()
    try:
        with path.open("rb") as handle:
            header = handle.read(16)
    except OSError:
        return ["unreadable_header"]

    if ext == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n"):
        return []
    if ext in {".jpg", ".jpeg"} and header.startswith(b"\xff\xd8\xff"):
        return []
    if ext == ".gif" and (header.startswith(b"GIF87a") or header.startswith(b"GIF89a")):
        return []
    if ext == ".bmp" and header.startswith(b"BM"):
        return []
    if ext == ".webp" and len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return []
    if ext in {".tif", ".tiff"} and (header.startswith(b"II*\x00") or header.startswith(b"MM\x00*")):
        return []
    return ["corrupt_image"]


def _format_date_bucket(mtime: float) -> str:
    try:
        return datetime.fromtimestamp(mtime).strftime("%Y-%m")
    except (OSError, OverflowError, ValueError):
        return "Unknown-Date"


def detect_project(rel_path: str, keywords: dict[str, tuple[str, ...]] | None = None) -> str:
    mapping = keywords or DEFAULT_PROJECT_KEYWORDS
    lower = rel_path.lower()
    tokens = set(TOKEN_SPLIT_RE.split(lower))
    for project, words in mapping.items():
        for word in words:
            if word.lower() in tokens:
                return project
    return "Unassigned"


def detect_stage(rel_path: str) -> str | None:
    """Detect CV split/retraining stage from path or filename."""
    lower = rel_path.lower()
    if any(phrase in lower for phrase in RETRAIN_PHRASES):
        return "retrain"
    tokens = set(TOKEN_SPLIT_RE.split(lower))
    if tokens & RETRAIN_TOKENS:
        return "retrain"
    if tokens & VAL_TOKENS:
        return "val"
    if tokens & TEST_TOKENS:
        return "test"
    if tokens & TRAIN_TOKENS:
        return "train"
    return None


def classify_base_type(path: Path) -> str:
    name_lower = path.name.lower()
    if name_lower in MANIFEST_FILENAMES or name_lower.endswith(".coco.json"):
        return "Manifests"
    ext = path.suffix.lower()
    for category, extensions in TYPE_EXTENSIONS.items():
        if ext in extensions:
            return category
    return "Other"


def _strip_mask_suffix(stem: str) -> tuple[str, bool]:
    lower = stem.lower()
    for suffix in MASK_SUFFIXES:
        if lower.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)], True
    return stem, False


def _looks_like_yolo_txt(path: Path, size: int) -> bool:
    if size == 0 or size > 2_000_000:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    return all(YOLO_LINE_RE.match(line) for line in lines[:20])


def _inspect_xml_or_json(path: Path, size: int) -> str | None:
    """Return 'labels', 'manifests', or None for XML/JSON annotation inspection."""
    if size == 0 or size > 5_000_000:
        return None
    ext = path.suffix.lower()
    try:
        sample = path.read_text(encoding="utf-8", errors="ignore")[:8192]
    except OSError:
        return None

    if ext == ".xml":
        if "<annotation" in sample and ("<bndbox" in sample or "<object" in sample or "<filename" in sample):
            return "labels"
    elif ext == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        if isinstance(data, dict):
            if "images" in data and "annotations" in data:
                return "manifests"
            if "shapes" in data and ("imagePath" in data or "imageData" in data):
                return "labels"
    return None


def _scan_source(
    src: Path,
    project_keywords: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[SourceFile], list[dict[str, str]]]:
    files: list[SourceFile] = []
    skipped: list[dict[str, str]] = []

    for root, dirs, filenames in os.walk(src, followlinks=False):
        root_path = Path(root)
        # Skip internal metadata dirs and do not traverse symlinked directories.
        pruned_dirs: list[str] = []
        for d in sorted(dirs):
            dir_path = root_path / d
            if d in {HISTORY_DIR_NAME, UNDONE_DIR_NAME}:
                skipped.append({"rel_path": dir_path.relative_to(src).as_posix(), "reason": "reserved_metadata_dir"})
                continue
            if dir_path.is_symlink():
                skipped.append({"rel_path": dir_path.relative_to(src).as_posix(), "reason": "symlink_dir_skipped"})
                continue
            pruned_dirs.append(d)
        dirs[:] = pruned_dirs

        for fname in sorted(filenames):
            fpath = root_path / fname
            rel_path = fpath.relative_to(src).as_posix()
            if fpath.is_symlink():
                skipped.append({"rel_path": rel_path, "reason": "symlink_skipped"})
                continue
            try:
                resolved = fpath.resolve(strict=True)
                if not _is_within(resolved, src):
                    skipped.append({"rel_path": rel_path, "reason": "outside_source_skipped"})
                    continue
                st = fpath.stat()
                if not fpath.is_file():
                    skipped.append({"rel_path": rel_path, "reason": "not_regular_file"})
                    continue
                sha = compute_sha256(fpath)
            except OSError as exc:
                skipped.append({"rel_path": rel_path, "reason": f"read_error: {exc.strerror or exc}"})
                continue

            base_type = classify_base_type(fpath)
            stage = detect_stage(rel_path)
            project = detect_project(rel_path, project_keywords)
            date_bucket = _format_date_bucket(st.st_mtime)
            warnings: list[str] = []
            is_mask = False
            image_stem: str | None = None
            cv_role: str | None = None

            if base_type == "Images":
                clean_stem, is_mask = _strip_mask_suffix(fpath.stem)
                image_stem = clean_stem.lower()
                cv_role = "masks" if is_mask else "images"
                warnings.extend(check_image_integrity(fpath, st.st_size))
            elif base_type == "Manifests":
                cv_role = "manifests"
            elif base_type == "Models":
                cv_role = "models"
            elif base_type == "Videos" and stage is not None:
                cv_role = "videos"

            files.append(
                SourceFile(
                    rel_path=rel_path,
                    abs_path=fpath,
                    size=st.st_size,
                    mtime=st.st_mtime,
                    date_bucket=date_bucket,
                    sha256=sha,
                    project=project,
                    stage=stage,
                    base_type=base_type,
                    is_mask=is_mask,
                    image_stem=image_stem,
                    cv_role=cv_role,
                    warnings=warnings,
                )
            )

    files.sort(key=lambda item: item.rel_path)
    return files, skipped


def _pair_cv_assets(files: list[SourceFile]) -> None:
    """Pair images with matching masks and sidecar labels (.txt, .xml, .json)."""
    images = [f for f in files if f.cv_role == "images" and f.image_stem]
    by_parent_stem: dict[tuple[str, str], list[SourceFile]] = {}
    by_grandparent_stem: dict[tuple[str, str], list[SourceFile]] = {}
    by_project_stem: dict[tuple[str, str], list[SourceFile]] = {}

    for img in images:
        p = Path(img.rel_path)
        parent = p.parent.as_posix()
        parent_name = p.parent.name.lower()
        grandparent = p.parent.parent.as_posix()
        stem = img.image_stem or ""
        by_parent_stem.setdefault((parent, stem), []).append(img)
        if parent_name in IMAGE_DIR_NAMES:
            by_grandparent_stem.setdefault((grandparent, stem), []).append(img)
        by_project_stem.setdefault((img.project, stem), []).append(img)

    paired_image_paths: set[str] = set()

    for f in files:
        if f.cv_role == "images":
            continue
        ext = Path(f.rel_path).suffix.lower()
        is_candidate_sidecar = f.is_mask or (ext in SIDECAR_EXTENSIONS and f.base_type != "Manifests")
        if not is_candidate_sidecar:
            continue

        p = Path(f.rel_path)
        stem = (f.image_stem if f.is_mask else p.stem).lower()
        parent = p.parent.as_posix()
        parent_name = p.parent.name.lower()
        grandparent = p.parent.parent.as_posix()

        # Check COCO manifest before treating a .json as a single-image label.
        if ext in {".xml", ".json"}:
            detected_role = _inspect_xml_or_json(f.abs_path, f.size)
            if detected_role == "manifests":
                f.base_type = "Manifests"
                f.cv_role = "manifests"
                continue

        matched: SourceFile | None = None
        same_dir = by_parent_stem.get((parent, stem), [])
        if len(same_dir) == 1:
            matched = same_dir[0]
        elif parent_name in LABEL_DIR_NAMES:
            sibling = by_grandparent_stem.get((grandparent, stem), [])
            if len(sibling) == 1:
                matched = sibling[0]
        if matched is None:
            proj_matches = by_project_stem.get((f.project, stem), [])
            if len(proj_matches) == 1:
                matched = proj_matches[0]

        if matched is not None:
            f.paired_with = matched.rel_path
            f.project = matched.project
            f.stage = matched.stage
            f.date_bucket = matched.date_bucket
            if f.is_mask:
                f.cv_role = "masks"
                f.base_type = "Masks"
            else:
                f.cv_role = "labels"
                f.base_type = "Annotations"
            if f.size == 0 and f.cv_role == "labels":
                if "empty_background_label" not in f.warnings:
                    f.warnings.append("empty_background_label")
            paired_image_paths.add(matched.rel_path)
        else:
            # Check if an unattached file is an orphan CV annotation.
            if f.is_mask:
                f.cv_role = "masks"
                f.base_type = "Masks"
                f.warnings.append("orphan_label")
            elif ext in {".xml", ".json"}:
                if _inspect_xml_or_json(f.abs_path, f.size) == "labels":
                    f.cv_role = "labels"
                    f.base_type = "Annotations"
                    f.warnings.append("orphan_label")
            elif ext == ".txt" and (
                parent_name in LABEL_DIR_NAMES or _looks_like_yolo_txt(f.abs_path, f.size)
            ):
                f.cv_role = "labels"
                f.base_type = "Annotations"
                f.warnings.append("orphan_label")

    # Flag images missing any companion annotation/mask.
    for img in images:
        if img.rel_path not in paired_image_paths:
            img.warnings.append("unlabeled_image")


def _sorted_dest_dir(f: SourceFile) -> Path:
    if f.cv_role is not None:
        stage = f.stage or "unsplit"
        return Path(SORTED_DIR_NAME) / f.project / "CV" / stage / f.date_bucket / f.cv_role
    return Path(SORTED_DIR_NAME) / f.project / f.base_type / f.date_bucket


def _reserve_path(desired: Path, used_paths: set[str], out_dir: Path) -> tuple[str, bool]:
    """Return a collision-safe relative POSIX path within out_dir."""
    candidate = desired
    renamed = False
    counter = 2
    while (
        candidate.as_posix().lower() in used_paths
        or (out_dir / candidate).exists()
    ):
        renamed = True
        candidate = desired.with_name(f"{desired.stem} ({counter}){desired.suffix}")
        counter += 1
    rel = candidate.as_posix()
    used_paths.add(rel.lower())
    return rel, renamed


def _reserve_image_with_sidecars(
    img: SourceFile,
    sidecars: list[SourceFile],
    dest_dir_fn,
    used_paths: set[str],
    out_dir: Path,
) -> tuple[dict[str, tuple[str, bool]], bool]:
    """Reserve collision-free paths keeping an image and its sidecars aligned by stem."""
    img_path = Path(img.rel_path)
    img_dir = dest_dir_fn(img)
    counter = 1
    while True:
        suffix_tag = "" if counter == 1 else f" ({counter})"
        img_target = img_dir / f"{img_path.stem}{suffix_tag}{img_path.suffix}"
        candidates: dict[str, Path] = {img.rel_path: img_target}
        for sc in sidecars:
            sc_path = Path(sc.rel_path)
            sc_dir = dest_dir_fn(sc)
            if sc.is_mask:
                clean_stem, _ = _strip_mask_suffix(sc_path.stem)
                mask_tail = sc_path.stem[len(clean_stem) :]
                sc_name = f"{clean_stem}{suffix_tag}{mask_tail}{sc_path.suffix}"
            else:
                sc_name = f"{sc_path.stem}{suffix_tag}{sc_path.suffix}"
            candidates[sc.rel_path] = sc_dir / sc_name

        conflict = False
        for target in candidates.values():
            if target.as_posix().lower() in used_paths or (out_dir / target).exists():
                conflict = True
                break
        if not conflict:
            renamed = counter > 1
            result: dict[str, tuple[str, bool]] = {}
            for rel_key, target in candidates.items():
                rel_dest = target.as_posix()
                used_paths.add(rel_dest.lower())
                result[rel_key] = (rel_dest, renamed)
            return result, renamed
        counter += 1


def _classify_leakage(canonical: SourceFile, duplicate: SourceFile) -> tuple[str, str]:
    c_stage = canonical.stage or "unsplit"
    d_stage = duplicate.stage or "unsplit"
    if canonical.cv_role == "images" or duplicate.cv_role == "images":
        if c_stage != d_stage:
            if d_stage == "retrain" or c_stage == "retrain":
                return (
                    "retrain_overlap",
                    f"retrain overlaps {c_stage if d_stage == 'retrain' else d_stage} ({canonical.rel_path})",
                )
            return (
                "cross_split_leakage",
                f"split leakage between {c_stage} and {d_stage} ({canonical.rel_path})",
            )
    return ("same_split", f"exact duplicate of {canonical.rel_path}")


def build_preview(
    source_dir: Path,
    output_dir: Path,
    project_keywords: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Scan source_dir, classify files, detect CV pairs & duplicates, and return a dry-run plan."""
    src, out = validate_directories(source_dir, output_dir)
    files, skipped = _scan_source(src, project_keywords)
    _pair_cv_assets(files)

    # Index sidecars by parent image rel_path so they always travel with their image.
    sidecars_by_image: dict[str, list[SourceFile]] = {}
    paired_sidecar_paths: set[str] = set()
    for f in files:
        if f.paired_with:
            sidecars_by_image.setdefault(f.paired_with, []).append(f)
            paired_sidecar_paths.add(f.rel_path)

    primary_files = [f for f in files if f.rel_path not in paired_sidecar_paths]
    # Deterministic ordering: keep canonical CV splits (train -> val -> test -> retrain -> unsplit) first.
    primary_files.sort(
        key=lambda f: (
            STAGE_PRIORITY.get(f.stage or "unsplit", 4),
            f.rel_path,
        )
    )

    used_paths: set[str] = set()
    seen_hashes: dict[str, SourceFile] = {}
    planned_by_rel: dict[str, PlannedItem] = {}

    for f in primary_files:
        sidecars = sorted(sidecars_by_image.get(f.rel_path, []), key=lambda s: s.rel_path)
        canonical = seen_hashes.get(f.sha256)

        if canonical is None:
            seen_hashes[f.sha256] = f
            if sidecars:
                reserved, _ = _reserve_image_with_sidecars(f, sidecars, _sorted_dest_dir, used_paths, out)
                img_dest, img_renamed = reserved[f.rel_path]
                planned_by_rel[f.rel_path] = PlannedItem(
                    rel_path=f.rel_path,
                    action="sort",
                    destination_rel=img_dest,
                    project=f.project,
                    category=f.base_type,
                    date_bucket=f.date_bucket,
                    sha256=f.sha256,
                    size=f.size,
                    cv_stage=f.stage or ("unsplit" if f.cv_role else None),
                    cv_role=f.cv_role,
                    renamed_for_collision=img_renamed,
                    warnings=list(f.warnings),
                )
                for sc in sidecars:
                    sc_dest, sc_renamed = reserved[sc.rel_path]
                    planned_by_rel[sc.rel_path] = PlannedItem(
                        rel_path=sc.rel_path,
                        action="sort",
                        destination_rel=sc_dest,
                        project=sc.project,
                        category=sc.base_type,
                        date_bucket=sc.date_bucket,
                        sha256=sc.sha256,
                        size=sc.size,
                        cv_stage=sc.stage or ("unsplit" if sc.cv_role else None),
                        cv_role=sc.cv_role,
                        paired_with=sc.paired_with,
                        renamed_for_collision=sc_renamed,
                        warnings=list(sc.warnings),
                    )
            else:
                dest_dir = _sorted_dest_dir(f)
                dest_rel, renamed = _reserve_path(dest_dir / Path(f.rel_path).name, used_paths, out)
                planned_by_rel[f.rel_path] = PlannedItem(
                    rel_path=f.rel_path,
                    action="sort",
                    destination_rel=dest_rel,
                    project=f.project,
                    category=f.base_type,
                    date_bucket=f.date_bucket,
                    sha256=f.sha256,
                    size=f.size,
                    cv_stage=f.stage or ("unsplit" if f.cv_role else None),
                    cv_role=f.cv_role,
                    renamed_for_collision=renamed,
                    warnings=list(f.warnings),
                )
        else:
            leak_type, leak_detail = _classify_leakage(canonical, f)
            dup_dir = Path(DUPLICATES_DIR_NAME) / f.sha256[:12]
            warnings = list(f.warnings)
            if leak_type == "cross_split_leakage":
                warnings.append("cross_split_leakage")
            elif leak_type == "retrain_overlap":
                warnings.append("retrain_overlap")

            if sidecars:
                reserved, _ = _reserve_image_with_sidecars(
                    f, sidecars, lambda _item, d=dup_dir: d, used_paths, out
                )
                img_dest, img_renamed = reserved[f.rel_path]
                planned_by_rel[f.rel_path] = PlannedItem(
                    rel_path=f.rel_path,
                    action="duplicate",
                    destination_rel=img_dest,
                    project=f.project,
                    category=f.base_type,
                    date_bucket=f.date_bucket,
                    sha256=f.sha256,
                    size=f.size,
                    cv_stage=f.stage or ("unsplit" if f.cv_role else None),
                    cv_role=f.cv_role,
                    duplicate_of=canonical.rel_path,
                    leakage_type=leak_type,
                    leakage_detail=leak_detail,
                    renamed_for_collision=img_renamed,
                    warnings=warnings,
                )
                for sc in sidecars:
                    sc_dest, sc_renamed = reserved[sc.rel_path]
                    sc_warnings = list(sc.warnings)
                    sc_warnings.append("quarantined_with_duplicate_image")
                    planned_by_rel[sc.rel_path] = PlannedItem(
                        rel_path=sc.rel_path,
                        action="duplicate_pair",
                        destination_rel=sc_dest,
                        project=sc.project,
                        category=sc.base_type,
                        date_bucket=sc.date_bucket,
                        sha256=sc.sha256,
                        size=sc.size,
                        cv_stage=sc.stage or ("unsplit" if sc.cv_role else None),
                        cv_role=sc.cv_role,
                        paired_with=sc.paired_with,
                        duplicate_of=canonical.rel_path,
                        leakage_type=leak_type,
                        leakage_detail=f"sidecar kept with duplicate {f.rel_path}",
                        renamed_for_collision=sc_renamed,
                        warnings=sc_warnings,
                    )
            else:
                dest_rel, renamed = _reserve_path(dup_dir / Path(f.rel_path).name, used_paths, out)
                planned_by_rel[f.rel_path] = PlannedItem(
                    rel_path=f.rel_path,
                    action="duplicate",
                    destination_rel=dest_rel,
                    project=f.project,
                    category=f.base_type,
                    date_bucket=f.date_bucket,
                    sha256=f.sha256,
                    size=f.size,
                    cv_stage=f.stage or ("unsplit" if f.cv_role else None),
                    cv_role=f.cv_role,
                    duplicate_of=canonical.rel_path,
                    leakage_type=leak_type,
                    leakage_detail=leak_detail,
                    renamed_for_collision=renamed,
                    warnings=warnings,
                )

    items = [planned_by_rel[key] for key in sorted(planned_by_rel)]
    summary = _build_summary(items, skipped)

    token_payload = {
        "source_dir": str(src),
        "output_dir": str(out),
        "files": [(f.rel_path, f.size, round(f.mtime, 6), f.sha256) for f in files],
        "items": [(i.rel_path, i.action, i.destination_rel) for i in items],
    }
    preview_token = hashlib.sha256(
        json.dumps(token_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "preview_token": preview_token,
        "generated_at": _utc_now_iso(),
        "source_dir": str(src),
        "output_dir": str(out),
        "summary": summary,
        "items": [asdict(i) for i in items],
        "skipped": skipped,
    }


def _build_summary(items: list[PlannedItem], skipped: list[dict[str, str]]) -> dict[str, Any]:
    by_project: dict[str, int] = {}
    by_category: dict[str, int] = {}
    cv_splits: dict[str, int] = {"train": 0, "val": 0, "test": 0, "retrain": 0, "unsplit": 0}
    leakage_count = 0
    retrain_overlap_count = 0
    unlabeled_images = 0
    orphan_labels = 0
    corrupt_or_empty = 0
    paired_images = 0
    paired_image_refs = {i.paired_with for i in items if i.paired_with}
    renamed_count = 0

    sorted_count = 0
    duplicate_count = 0
    duplicate_pair_count = 0

    for item in items:
        by_project[item.project] = by_project.get(item.project, 0) + 1
        by_category[item.category] = by_category.get(item.category, 0) + 1
        if item.action == "sort":
            sorted_count += 1
        elif item.action == "duplicate":
            duplicate_count += 1
        elif item.action == "duplicate_pair":
            duplicate_pair_count += 1
        if item.renamed_for_collision:
            renamed_count += 1
        if item.cv_role is not None and item.cv_stage:
            cv_splits[item.cv_stage] = cv_splits.get(item.cv_stage, 0) + 1
        if item.cv_role == "images" and item.rel_path in paired_image_refs:
            paired_images += 1
        if item.action == "duplicate":
            if item.leakage_type == "cross_split_leakage":
                leakage_count += 1
            elif item.leakage_type == "retrain_overlap":
                retrain_overlap_count += 1
        if "unlabeled_image" in item.warnings:
            unlabeled_images += 1
        if "orphan_label" in item.warnings:
            orphan_labels += 1
        if "corrupt_image" in item.warnings or "empty_file" in item.warnings:
            corrupt_or_empty += 1

    return {
        "total_files": len(items),
        "sorted_count": sorted_count,
        "duplicate_count": duplicate_count,
        "duplicate_pair_count": duplicate_pair_count,
        "renamed_count": renamed_count,
        "skipped_count": len(skipped),
        "by_project": dict(sorted(by_project.items())),
        "by_category": dict(sorted(by_category.items())),
        "cv": {
            "splits": cv_splits,
            "paired_images": paired_images,
            "unlabeled_images": unlabeled_images,
            "orphan_labels": orphan_labels,
            "cross_split_leakage": leakage_count,
            "retrain_overlap": retrain_overlap_count,
            "corrupt_or_empty_images": corrupt_or_empty,
        },
    }


def apply_plan(
    source_dir: Path,
    output_dir: Path,
    preview_token: str | None,
    project_keywords: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Copy files according to the validated preview plan and save an undo manifest."""
    if not preview_token or not isinstance(preview_token, str):
        raise PreviewRequiredError("Preview is required before applying changes.")

    src, out = validate_directories(source_dir, output_dir)
    plan = build_preview(src, out, project_keywords)
    if plan["preview_token"] != preview_token:
        raise StalePreviewError(
            "Preview is outdated because input or output files changed. Run Preview again."
        )

    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    created_files: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    out.mkdir(parents=True, exist_ok=True)
    for item in plan["items"]:
        src_file = src / Path(item["rel_path"])
        dest_file = out / Path(item["destination_rel"])
        try:
            # Guard against destination escaping output_dir or already existing.
            if not _is_within(dest_file.resolve(), out):
                raise SorterError("Destination escaped output directory.")
            if dest_file.exists():
                raise SorterError(f"Destination already exists, refusing overwrite: {item['destination_rel']}")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dest_file)
            created_files.append(
                {
                    "source_rel": item["rel_path"],
                    "destination_rel": item["destination_rel"],
                    "action": item["action"],
                    "sha256": item["sha256"],
                }
            )
        except (OSError, SorterError) as exc:
            errors.append(
                {
                    "rel_path": item["rel_path"],
                    "destination_rel": item["destination_rel"],
                    "error": str(exc),
                }
            )

    manifest = {
        "run_id": run_id,
        "status": "active",
        "created_at": _utc_now_iso(),
        "undone_at": None,
        "source_dir": str(src),
        "output_dir": str(out),
        "preview_token": preview_token,
        "summary": plan["summary"],
        "created_files": created_files,
        "moved_on_undo": [],
        "errors": errors,
        "skipped": plan["skipped"],
    }

    history_dir = out / HISTORY_DIR_NAME
    history_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = history_dir / f"{run_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def list_history(output_dir: Path) -> list[dict[str, Any]]:
    """Return saved run manifests newest-first."""
    history_dir = Path(output_dir).resolve() / HISTORY_DIR_NAME
    if not history_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(history_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "run_id" in data:
            runs.append(data)
    return runs


def undo_run(output_dir: Path, run_id: str) -> dict[str, Any]:
    """Undo a run without deleting: move created output files to output/_undone/<run_id>/."""
    if not run_id or not RUN_ID_RE.match(run_id):
        raise UndoError("Invalid run ID.")

    out = Path(output_dir).resolve()
    manifest_path = out / HISTORY_DIR_NAME / f"{run_id}.json"
    if not _is_within(manifest_path.resolve(), out) or not manifest_path.is_file():
        raise UndoError(f"Run manifest not found: {run_id}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UndoError(f"Could not read run manifest: {exc}") from exc

    if manifest.get("status") == "undone":
        raise UndoError(f"Run {run_id} has already been undone.")

    undone_root = out / UNDONE_DIR_NAME / run_id
    moved: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    for entry in manifest.get("created_files", []):
        rel_dest = entry.get("destination_rel", "")
        current_path = out / Path(rel_dest)
        if not _is_within(current_path.resolve(), out):
            errors.append({"destination_rel": rel_dest, "error": "path_outside_output"})
            continue
        if not current_path.exists():
            errors.append({"destination_rel": rel_dest, "error": "file_missing"})
            continue

        archive_target = undone_root / Path(rel_dest)
        counter = 2
        while archive_target.exists():
            archive_target = archive_target.with_name(
                f"{archive_target.stem} ({counter}){archive_target.suffix}"
            )
            counter += 1

        try:
            archive_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_path), str(archive_target))
            moved.append(
                {
                    "from_rel": rel_dest,
                    "to_rel": archive_target.relative_to(out).as_posix(),
                }
            )
        except OSError as exc:
            errors.append({"destination_rel": rel_dest, "error": str(exc)})

    manifest["status"] = "undone"
    manifest["undone_at"] = _utc_now_iso()
    manifest["moved_on_undo"] = moved
    manifest["undo_errors"] = errors
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
