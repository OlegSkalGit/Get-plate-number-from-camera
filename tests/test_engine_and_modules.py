import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from scripts.engine.camera_manager import STREAM_PREFIXES, _is_in_staging_dir, _is_mod_enabled
from scripts.modules import faces, people, plates, video


class TestCameraManagerHelpers(unittest.TestCase):
    def test_srt_in_stream_prefixes(self):
        self.assertIn("srt://", STREAM_PREFIXES)

    def test_staging_dir_exact_component_match(self):
        base = r"C:\archive\cam1\video"
        self.assertTrue(_is_in_staging_dir(r"C:\archive\cam1\video\_staging", base))
        self.assertTrue(_is_in_staging_dir(r"C:\archive\cam1\video\_staging\sub", base))
        # Substring inside folder name must NOT trigger false positive
        self.assertFalse(_is_in_staging_dir(r"C:\archive\cam1\video\cam_staging_area", base))
        self.assertFalse(_is_in_staging_dir(r"C:\archive\cam1\video\2026-01-01", base))

    def test_is_mod_enabled_defaults(self):
        self.assertTrue(_is_mod_enabled({}, {"default_enabled": True}))
        self.assertFalse(_is_mod_enabled({}, {"default_enabled": False}))
        self.assertFalse(_is_mod_enabled({"on": False}, {"default_enabled": True}))
        self.assertTrue(_is_mod_enabled({"on": True}, {"default_enabled": False}))


class TestVideoModule(unittest.TestCase):
    def test_restart_if_mode_changed_skips_unrelated_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = video.VideoEngine(
                base_dir=tmp,
                config={"on": True, "codec": "copy"},
                output_dir=os.path.join(tmp, "video"),
                source="rtsp://10.0.0.1/main",
            )
            eng.is_running = True
            eng._running_direct_copy = eng.is_direct_copy_active()
            eng._mode_restart_needed = False

            with mock.patch.object(eng, "stop") as m_stop, mock.patch.object(eng, "start") as m_start:
                # Unrelated config update (e.g. retention_days) must NOT restart writer
                eng.update_config(
                    {"on": True, "codec": "copy", "retention_days": 14},
                    source="rtsp://10.0.0.1/main",
                )
                eng.restart_if_mode_changed()
                m_stop.assert_not_called()
                m_start.assert_not_called()

                # Switching codec copy -> libx264 MUST trigger restart
                eng.update_config(
                    {"on": True, "codec": "libx264", "retention_days": 14},
                    source="rtsp://10.0.0.1/main",
                )
                eng.restart_if_mode_changed()
                m_stop.assert_called_once()
                m_start.assert_called_once()

    def test_is_file_busy_protects_sidecar_and_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "video")
            eng = video.VideoEngine(base_dir=tmp, config={"video": {"on": False}}, output_dir=out_dir)
            seg_path = os.path.join(out_dir, "2026-01-01", "12-00-00.mp4")
            json_path = os.path.splitext(seg_path)[0] + ".json"
            eng.active_filepath = seg_path

            self.assertTrue(eng.is_file_busy(seg_path))
            self.assertTrue(eng.is_file_busy(json_path))
            self.assertTrue(eng.is_file_busy(os.path.join(out_dir, "_staging", "tmp.mp4")))
            self.assertFalse(eng.is_file_busy(os.path.join(out_dir, "2026-01-01", "other.mp4")))

    def test_set_ai_object_present_updates_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = video.VideoEngine(base_dir=tmp, config={"video": {"on": False}}, output_dir=os.path.join(tmp, "video"))
            self.assertFalse(eng._ai_object_present)
            eng.set_ai_object_present(True)
            self.assertTrue(eng._ai_object_present)
            eng.set_ai_object_present(False)
            self.assertFalse(eng._ai_object_present)


class TestPeopleModule(unittest.TestCase):
    def test_static_parked_vehicles_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = people.PersonEngine(
                base_dir=tmp,
                config={"people": {"on": False}},
                detector=mock.MagicMock(),
                output_dir=os.path.join(tmp, "people"),
            )
            car_det = [{"class_id": 2, "box": (100, 100, 300, 260)}]
            # First sighting is NOT considered static
            self.assertFalse(eng._is_static_parked_vehicles_only(car_det))
            # Same stationary car repeated → static_only=True
            self.assertTrue(eng._is_static_parked_vehicles_only(car_det))
            # If a person enters, NOT static_only
            person_and_car = car_det + [{"class_id": 0, "box": (400, 120, 460, 280)}]
            self.assertFalse(eng._is_static_parked_vehicles_only(person_and_car))

    def test_yolo_predict_batch_safe_when_cv2_none(self):
        det = object.__new__(people.PersonDetector)
        det.session = mock.MagicMock()
        det.input_w = 640
        det.input_h = 640
        with mock.patch.object(people, "cv2", None):
            results, ok_flags = det.predict_batch([(np.zeros((64, 64, 3), dtype=np.uint8), 0.45, True, True)])
            self.assertEqual(results, [[]])
            self.assertEqual(ok_flags, [True])


class TestPlatesModule(unittest.TestCase):
    def test_plate_track_does_not_retain_multiple_full_frames(self):
        crop0 = np.zeros((32, 96, 3), dtype=np.uint8)
        full0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        track = plates.PlateTrack(1, (10, 10, 110, 50), crop0, full0, "AA1230BB", 0.85, 45.0, frame_ts=100.0, seen_ts=100.0)
        for i in range(1, 7):
            crop = np.zeros((32, 96, 3), dtype=np.uint8)
            full = np.zeros((1080, 1920, 3), dtype=np.uint8)
            track.update((10, 10, 110, 50), crop, full, f"AA123{i}BB", 0.90 + i * 0.01, 50.0 + i, frame_ts=100.0 + i, seen_ts=100.0 + i)
        # No entry in best_candidates_by_text should retain a full uncompressed frame
        for rec in track.best_candidates_by_text.values():
            self.assertNotIn("frame", rec)
        self.assertIsNotNone(track.best_frame)

    def test_plate_db_atomic_save_creates_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "plates_db", "plates.json")
            db = plates._BasePlateDB(db_path, allow_disk_write=True)
            db.add_plate_record("AA1111BB", label="VIP", status="whitelist")
            self.assertTrue(os.path.isfile(db_path))
            db.add_plate_record("AA2222CC", label="Guest", status="normal")
            self.assertTrue(os.path.isfile(db_path + ".bak"))


class TestFacesModule(unittest.TestCase):
    def test_scrfd_init_params_all_output_counts(self):
        def _make_scrfd(num_outputs):
            obj = object.__new__(faces.SCRFDDetector)
            obj.session = mock.MagicMock()
            obj.session.get_outputs.return_value = [mock.MagicMock() for _ in range(num_outputs)]
            obj._init_params()
            return obj

        s6 = _make_scrfd(6)
        self.assertEqual((s6.fmc, s6.has_kps, s6._feat_stride_fpn), (3, False, [8, 16, 32]))
        s9 = _make_scrfd(9)
        self.assertEqual((s9.fmc, s9.has_kps, s9._feat_stride_fpn), (3, True, [8, 16, 32]))
        s10 = _make_scrfd(10)
        self.assertEqual((s10.fmc, s10.has_kps, s10._feat_stride_fpn), (5, False, [8, 16, 32, 64, 128]))
        s15 = _make_scrfd(15)
        self.assertEqual((s15.fmc, s15.has_kps, s15._feat_stride_fpn), (5, True, [8, 16, 32, 64, 128]))

    def test_head_pose_angles_normalized(self):
        kps = np.array(
            [
                [100.0, 100.0],
                [160.0, 100.0],
                [130.0, 130.0],
                [105.0, 165.0],
                [155.0, 165.0],
            ],
            dtype=np.float32,
        )
        yaw, pitch, roll = faces.estimate_head_pose_pnp(kps, 300, 300)
        for ang in (yaw, pitch, roll):
            self.assertGreaterEqual(ang, -180.0)
            self.assertLessEqual(ang, 180.0)

    def test_face_db_mixed_embedding_dimensions_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "faces_db", "faces.txt")
            db = faces._BaseFaceDB(db_path, allow_disk_write=True)
            v512 = np.ones(512, dtype=np.float32)
            v512 /= np.linalg.norm(v512)
            v256 = np.ones(256, dtype=np.float32)
            v256 /= np.linalg.norm(v256)
            db.known_templates = [
                {"id": "u512", "name": "Person512", "ignore": False, "vector": v512, "gallery": [v512]},
                {"id": "u256", "name": "Person256", "ignore": False, "vector": v256, "gallery": [v256]},
            ]
            db._db_gen += 1
            with db._db_lock:
                idx, sim = db._find_best_match_locked_in(db.known_templates, v512)
            self.assertEqual(idx, 0)
            self.assertAlmostEqual(sim, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
