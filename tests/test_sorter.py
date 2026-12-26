"""Unit and HTTP smoke tests for CV Folder Sorter."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from unittest import mock

from sample_data import _make_png, generate_sample_dataset
from server import make_server
from sorter import (
    PreviewRequiredError,
    SorterError,
    StalePreviewError,
    UndoError,
    apply_plan,
    build_preview,
    list_history,
    undo_run,
)


def _snapshot_tree(root: Path) -> list[tuple[str, int, int, str]]:
    """Capture deterministic snapshot (rel_path, size, mtime_ns, sha256) of a tree."""
    entries: list[tuple[str, int, int, str]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        st = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append((path.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns, digest))
    return entries


class FolderSorterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.src = self.base / "messy_input"
        self.out = self.base / "output"
        generate_sample_dataset(self.src)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _item_map(self, plan: dict) -> dict[str, dict]:
        return {item["rel_path"]: item for item in plan["items"]}

    def test_type_date_project_classification(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        self.assertEqual(
            items["downloads/acme_invoice_2026.pdf"]["destination_rel"],
            "sorted/acme_ops/Documents/2026-10/acme_invoice_2026.pdf",
        )
        self.assertEqual(
            items["downloads/acme_q4_budget.xlsx"]["destination_rel"],
            "sorted/acme_ops/Spreadsheets/2026-10/acme_q4_budget.xlsx",
        )
        self.assertEqual(
            items["downloads/onboarding_notes.md"]["destination_rel"],
            "sorted/onboarding/Documents/2026-07/onboarding_notes.md",
        )
        self.assertEqual(
            items["downloads/raw_export.zip"]["destination_rel"],
            "sorted/Unassigned/Archives/2026-11/raw_export.zip",
        )
        self.assertEqual(
            items["downloads/mystery_sensor.xyzbin"]["destination_rel"],
            "sorted/Unassigned/Other/2026-12/mystery_sensor.xyzbin",
        )

    def test_cv_roles_splits_and_retraining_pairing(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        # YOLO image + label + mask stay aligned under train split
        self.assertEqual(
            items["pcb_drop/train/images/pcb_001.png"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-09/images/pcb_001.png",
        )
        self.assertEqual(
            items["pcb_drop/train/labels/pcb_001.txt"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-09/labels/pcb_001.txt",
        )
        self.assertEqual(
            items["pcb_drop/train/masks/pcb_001_mask.png"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-09/masks/pcb_001_mask.png",
        )
        self.assertEqual(
            items["pcb_drop/train/labels/pcb_001.txt"]["paired_with"],
            "pcb_drop/train/images/pcb_001.png",
        )

        # Retrain split must NOT be misclassified as train
        self.assertEqual(items["pcb_retrain_hard_neg/pcb_hn_01.png"]["cv_stage"], "retrain")
        self.assertEqual(items["pcb_retrain_hard_neg/pcb_hn_01.txt"]["cv_stage"], "retrain")
        self.assertEqual(
            items["warehouse_ppe/retrain_drift/ppe_clip_01.mp4"]["destination_rel"],
            "sorted/warehouse_ppe/CV/retrain/2026-12/videos/ppe_clip_01.mp4",
        )

        # Eval maps to test, manifests & models classified cleanly
        self.assertEqual(items["warehouse_ppe/eval/ppe_eval_01.jpg"]["cv_stage"], "test")
        self.assertEqual(items["pcb_drop/data.yaml"]["cv_role"], "manifests")
        self.assertEqual(items["pcb_drop/classes.txt"]["cv_role"], "manifests")
        self.assertEqual(items["retail_misc/annotations.json"]["cv_role"], "manifests")
        self.assertEqual(items["pcb_drop/models/pcb_yolo_best.pt"]["cv_role"], "models")
        self.assertEqual(items["warehouse_ppe/ppe_detector.onnx"]["cv_role"], "models")

    def test_identical_empty_background_labels_not_quarantined(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        for rel in ("pcb_drop/train/pcb_bg_01.txt", "pcb_drop/train/pcb_bg_02.txt"):
            self.assertEqual(items[rel]["action"], "sort")
            self.assertIn("empty_background_label", items[rel]["warnings"])
            self.assertTrue(items[rel]["destination_rel"].startswith("sorted/pcb_defect/CV/train/"))

    def test_cv_qa_warnings(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        self.assertIn("unlabeled_image", items["retail_misc/shelf_002_unlabeled.png"]["warnings"])
        self.assertIn("orphan_label", items["pcb_drop/misc_labels/pcb_orphan_999.txt"]["warnings"])
        self.assertIn("corrupt_image", items["pcb_drop/train/pcb_corrupt_009.png"]["warnings"])
        self.assertIn("empty_file", items["pcb_drop/train/pcb_empty_010.jpg"]["warnings"])

    def test_duplicate_detection_and_cross_split_leakage(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        # Cross-split leakage: train kept, val quarantined with its sidecar label
        val_dup = items["pcb_drop/val/pcb_001_val_copy.png"]
        self.assertEqual(val_dup["action"], "duplicate")
        self.assertEqual(val_dup["leakage_type"], "cross_split_leakage")
        self.assertEqual(val_dup["duplicate_of"], "pcb_drop/train/images/pcb_001.png")
        self.assertTrue(val_dup["destination_rel"].startswith("duplicates/"))

        val_pair = items["pcb_drop/val/pcb_001_val_copy.txt"]
        self.assertEqual(val_pair["action"], "duplicate_pair")
        self.assertEqual(Path(val_pair["destination_rel"]).parent, Path(val_dup["destination_rel"]).parent)

        # Retrain overlap
        retrain_dup = items["pcb_retrain_feedback/pcb_feedback_dup.png"]
        self.assertEqual(retrain_dup["action"], "duplicate")
        self.assertEqual(retrain_dup["leakage_type"], "retrain_overlap")
        self.assertEqual(retrain_dup["duplicate_of"], "pcb_drop/train/images/pcb_002.png")

        # Same-split duplicate
        ppe_dup = items["warehouse_ppe/train/ppe_001_backup.jpg"]
        self.assertEqual(ppe_dup["action"], "duplicate")
        self.assertEqual(ppe_dup["leakage_type"], "same_split")

        self.assertEqual(plan["summary"]["cv"]["cross_split_leakage"], 1)
        self.assertEqual(plan["summary"]["cv"]["retrain_overlap"], 1)

    def test_collision_renaming_general_and_cv_pairs(self) -> None:
        plan = build_preview(self.src, self.out)
        items = self._item_map(plan)

        self.assertEqual(
            items["downloads/folder_a/notes.txt"]["destination_rel"],
            "sorted/Unassigned/Documents/2026-10/notes.txt",
        )
        self.assertEqual(
            items["downloads/folder_b/notes.txt"]["destination_rel"],
            "sorted/Unassigned/Documents/2026-10/notes (2).txt",
        )
        self.assertTrue(items["downloads/folder_b/notes.txt"]["renamed_for_collision"])

        # Isolated CV pair collision test
        cv_src = self.base / "cv_collide_src"
        cv_out = self.base / "cv_collide_out"
        ts = datetime(2026, 10, 10, 12, 0, 0).timestamp()
        for folder, color, box in (
            ("batch_a", (10, 20, 30), "0 0.5 0.5 0.2 0.2\n"),
            ("batch_b", (11, 22, 33), "0 0.4 0.4 0.3 0.3\n"),
        ):
            d = cv_src / "pcb_train" / folder
            d.mkdir(parents=True, exist_ok=True)
            img = d / "frame.png"
            lbl = d / "frame.txt"
            img.write_bytes(_make_png(color))
            lbl.write_text(box, encoding="utf-8")
            os.utime(img, (ts, ts))
            os.utime(lbl, (ts, ts))

        cv_plan = build_preview(cv_src, cv_out)
        cv_items = self._item_map(cv_plan)
        self.assertEqual(
            cv_items["pcb_train/batch_a/frame.png"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-10/images/frame.png",
        )
        self.assertEqual(
            cv_items["pcb_train/batch_b/frame.png"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-10/images/frame (2).png",
        )
        self.assertEqual(
            cv_items["pcb_train/batch_b/frame.txt"]["destination_rel"],
            "sorted/pcb_defect/CV/train/2026-10/labels/frame (2).txt",
        )

    def test_preview_required_and_stale_token_rejected(self) -> None:
        with self.assertRaises(PreviewRequiredError):
            apply_plan(self.src, self.out, None)
        with self.assertRaises(PreviewRequiredError):
            apply_plan(self.src, self.out, "")

        plan = build_preview(self.src, self.out)
        # Mutate a temp copy of input (not sample_data) after preview
        extra = self.src / "downloads" / "late_arrival.txt"
        extra.write_text("arrived after preview\n", encoding="utf-8")

        with self.assertRaises(StalePreviewError):
            apply_plan(self.src, self.out, plan["preview_token"])

    def test_originals_immutable_and_undo_never_deletes(self) -> None:
        before = _snapshot_tree(self.src)
        plan = build_preview(self.src, self.out)
        self.assertEqual(before, _snapshot_tree(self.src))

        manifest = apply_plan(self.src, self.out, plan["preview_token"])
        self.assertEqual(before, _snapshot_tree(self.src))
        self.assertEqual(len(manifest["created_files"]), plan["summary"]["total_files"])
        self.assertEqual(manifest["errors"], [])

        for entry in manifest["created_files"]:
            self.assertTrue((self.out / entry["destination_rel"]).is_file())

        undone = undo_run(self.out, manifest["run_id"])
        self.assertEqual(before, _snapshot_tree(self.src))
        self.assertEqual(undone["status"], "undone")
        self.assertEqual(len(undone["moved_on_undo"]), len(manifest["created_files"]))

        for entry in manifest["created_files"]:
            self.assertFalse((self.out / entry["destination_rel"]).exists())
            self.assertTrue((self.out / "_undone" / manifest["run_id"] / entry["destination_rel"]).is_file())

        with self.assertRaises(UndoError):
            undo_run(self.out, manifest["run_id"])

    def test_apply_twice_does_not_overwrite_and_undo_is_isolated(self) -> None:
        plan1 = build_preview(self.src, self.out)
        run1 = apply_plan(self.src, self.out, plan1["preview_token"])

        plan2 = build_preview(self.src, self.out)
        run2 = apply_plan(self.src, self.out, plan2["preview_token"])

        self.assertTrue(all(item["renamed_for_collision"] for item in plan2["items"]))
        undo_run(self.out, run2["run_id"])

        for entry in run1["created_files"]:
            self.assertTrue((self.out / entry["destination_rel"]).is_file())

    def test_error_handling_paths_and_run_ids(self) -> None:
        with self.assertRaises(SorterError):
            build_preview(self.base / "missing", self.out)

        file_path = self.base / "not_a_dir.txt"
        file_path.write_text("hi", encoding="utf-8")
        with self.assertRaises(SorterError):
            build_preview(file_path, self.out)

        with self.assertRaises(SorterError):
            build_preview(self.src, self.src)

        with self.assertRaises(SorterError):
            build_preview(self.src, self.src / "nested_out")

        with self.assertRaises(SorterError):
            build_preview(self.src, self.base)

        with self.assertRaises(UndoError):
            undo_run(self.out, "../escape")
        with self.assertRaises(UndoError):
            undo_run(self.out, "nonexistent_run")

    def test_per_file_copy_error_resilience(self) -> None:
        plan = build_preview(self.src, self.out)
        real_copy2 = shutil.copy2
        failing_target = plan["items"][0]["rel_path"]

        def flaky_copy(src_file: Path, dst_file: Path):
            if Path(src_file).as_posix().endswith(failing_target):
                raise OSError("Simulated disk write failure")
            return real_copy2(src_file, dst_file)

        with mock.patch("sorter.shutil.copy2", side_effect=flaky_copy):
            manifest = apply_plan(self.src, self.out, plan["preview_token"])

        self.assertEqual(len(manifest["errors"]), 1)
        self.assertEqual(manifest["errors"][0]["rel_path"], failing_target)
        self.assertEqual(len(manifest["created_files"]), len(plan["items"]) - 1)
        self.assertEqual(len(list_history(self.out)), 1)

        undone = undo_run(self.out, manifest["run_id"])
        self.assertEqual(len(undone["moved_on_undo"]), len(manifest["created_files"]))

    def test_http_server_end_to_end(self) -> None:
        server = make_server(host="127.0.0.1", port=0, source_dir=self.src, output_dir=self.out)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"

            with urllib.request.urlopen(f"{base_url}/") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn(b"CV Folder Sorter", resp.read())

            with urllib.request.urlopen(f"{base_url}/api/status") as resp:
                status = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(status["copy_only"])
                self.assertTrue(status["never_delete"])

            # Apply without preview must fail with 400
            req = urllib.request.Request(
                f"{base_url}/api/apply",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()

            # Preview
            req = urllib.request.Request(
                f"{base_url}/api/preview",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                plan = json.loads(resp.read().decode("utf-8"))
                token = plan["preview_token"]

            # Apply with token
            req = urllib.request.Request(
                f"{base_url}/api/apply",
                data=json.dumps({"preview_token": token}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))["manifest"]
                run_id = manifest["run_id"]

            # History lists active run
            with urllib.request.urlopen(f"{base_url}/api/history") as resp:
                runs = json.loads(resp.read().decode("utf-8"))["runs"]
                self.assertEqual(len(runs), 1)
                self.assertEqual(runs[0]["status"], "active")

            # Undo
            req = urllib.request.Request(
                f"{base_url}/api/undo",
                data=json.dumps({"run_id": run_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                undone = json.loads(resp.read().decode("utf-8"))["manifest"]
                self.assertEqual(undone["status"], "undone")

            # Second undo rejected with 400
            req = urllib.request.Request(
                f"{base_url}/api/undo",
                data=json.dumps({"run_id": run_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()

            # Directory switching via API
            alt_src = self.base / "alt_input"
            alt_out = self.base / "alt_output"
            alt_src.mkdir(parents=True, exist_ok=True)
            (alt_src / "pcb_new_train_01.png").write_bytes(_make_png((9, 90, 180)))
            alt_before = _snapshot_tree(alt_src)

            # Reject overlapping directory
            req = urllib.request.Request(
                f"{base_url}/api/set-directories",
                data=json.dumps({"source_dir": str(alt_src), "output_dir": str(alt_src / "sub")}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()

            # Valid switch
            req = urllib.request.Request(
                f"{base_url}/api/set-directories",
                data=json.dumps({"source_dir": str(alt_src), "output_dir": str(alt_out)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                switched = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(Path(switched["status"]["source_dir"]), alt_src.resolve())
                self.assertEqual(Path(switched["status"]["output_dir"]), alt_out.resolve())
                self.assertFalse(switched["status"]["using_sample_data"])
                self.assertEqual(switched["runs"], [])

            # Preview/apply/undo on switched folder keeps alt_src untouched
            req = urllib.request.Request(
                f"{base_url}/api/preview",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                alt_plan = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(alt_plan["summary"]["total_files"], 1)
                alt_token = alt_plan["preview_token"]

            req = urllib.request.Request(
                f"{base_url}/api/apply",
                data=json.dumps({"preview_token": alt_token}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                alt_manifest = json.loads(resp.read().decode("utf-8"))["manifest"]
                self.assertEqual(len(alt_manifest["created_files"]), 1)
            self.assertEqual(alt_before, _snapshot_tree(alt_src))

            # Browse endpoint (mocked native picker + invalid kind)
            with mock.patch("server._pick_folder_native", return_value=str(alt_src)):
                req = urllib.request.Request(
                    f"{base_url}/api/browse-directory",
                    data=json.dumps({"kind": "input"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    picked = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(picked["path"], str(alt_src))
                    self.assertFalse(picked["cancelled"])

            with mock.patch("server._pick_folder_native", return_value=None):
                req = urllib.request.Request(
                    f"{base_url}/api/browse-directory",
                    data=json.dumps({"kind": "output"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    cancelled = json.loads(resp.read().decode("utf-8"))
                    self.assertIsNone(cancelled["path"])
                    self.assertTrue(cancelled["cancelled"])

            req = urllib.request.Request(
                f"{base_url}/api/browse-directory",
                data=json.dumps({"kind": "invalid"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
