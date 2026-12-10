import base64
import hashlib
import hmac
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from scripts.core import security
from scripts.core.archive_index import ArchiveIndex
from scripts.core.config_manager import (
    ConfigManager,
    ensure_monitor_hierarchy,
    sanitize_cam_uuid,
)
from scripts.core.i18n import LanguageManager, _SafeTranslationFormatter
from scripts.core.io_pool import flush_io, submit_io
from scripts.core.module_registry import ModuleRegistry


class TestSecurity(unittest.TestCase):
    def test_scrypt_create_and_verify(self):
        auth_cfg, key = security.create_auth_material("StrongPass!123")
        self.assertTrue(auth_cfg["enabled"])
        self.assertEqual(auth_cfg["kdf"], security.KDF_SCRYPT)
        ok, derived = security.verify_and_derive("StrongPass!123", auth_cfg)
        self.assertTrue(ok)
        self.assertEqual(derived, key)

        bad_ok, bad_key = security.verify_and_derive("WrongPass", auth_cfg)
        self.assertFalse(bad_ok)
        self.assertIsNone(bad_key)

    def test_legacy_pbkdf2_verify_compat(self):
        salt = os.urandom(16)
        master = hashlib.pbkdf2_hmac("sha256", b"LegacyPass", salt, 10000, dklen=32)
        verifier, enc_key_expected = security._derive_keys(master)
        auth_cfg = {
            "enabled": True,
            "kdf": "pbkdf2_sha256",
            "iterations": 10000,
            "salt": base64.b64encode(salt).decode("ascii"),
            "verifier": base64.b64encode(verifier).decode("ascii"),
        }
        ok, enc_key = security.verify_and_derive("LegacyPass", auth_cfg)
        self.assertTrue(ok)
        self.assertEqual(enc_key, enc_key_expected)

    def test_context_bound_encryption_prevents_swap(self):
        _, key = security.create_auth_material("Secret#42")
        ct = security.encrypt_source("rtsp://user:pw@10.0.0.1/stream", key, context="cam1:main_source")
        self.assertTrue(security.is_encrypted_source(ct))
        self.assertTrue(ct.startswith(("enc:v2:", "enc:s2:")))

        pt = security.decrypt_source(ct, key, context="cam1:main_source")
        self.assertEqual(pt, "rtsp://user:pw@10.0.0.1/stream")

        # Swapping ciphertext to another camera or field MUST fail authentication
        with self.assertRaises(ValueError):
            security.decrypt_source(ct, key, context="cam2:main_source")

    def test_fallback_hmac_ctr_s2_and_legacy_s1(self):
        key = os.urandom(32)
        with mock.patch.object(security, "_BCRYPT", None):
            ct = security.encrypt_source("rtsp://cam/sub", key, context="c1:sub_source")
            self.assertTrue(ct.startswith("enc:s2:"))
            self.assertEqual(security.decrypt_source(ct, key, context="c1:sub_source"), "rtsp://cam/sub")
            with self.assertRaises(ValueError):
                security.decrypt_source(ct, key, context="c2:sub_source")

        # Legacy s1 stream cipher backward compatibility
        nonce = os.urandom(16)
        raw = b"rtsp://legacy/stream"
        c_key = hmac.new(key, b"s1-enc", hashlib.sha256).digest()
        m_key = hmac.new(key, b"s1-mac", hashlib.sha256).digest()
        ks = security._s1_keystream(c_key, nonce, len(raw))
        ct_bytes = bytes(a ^ b for a, b in zip(raw, ks))
        tag = hmac.new(m_key, security._AAD_S1 + nonce + ct_bytes, hashlib.sha256).digest()
        legacy_s1 = "enc:s1:" + base64.b64encode(nonce + tag + ct_bytes).decode("ascii")
        self.assertEqual(security.decrypt_source(legacy_s1, key, context="ignored"), "rtsp://legacy/stream")

    def test_config_integrity_mac_detects_tampering(self):
        key = os.urandom(32)
        cfg = {
            "general": {"operation_mode": "operator", "kiosk_mode": True, "auth": {"enabled": True}},
            "cameras": [{"uuid": "abc", "main_source": "enc:v2:xxx", "sub_source": ""}],
        }
        cfg["general"]["auth"]["cfg_mac"] = security.compute_config_integrity_mac(cfg, key)
        self.assertTrue(security.verify_config_integrity_mac(cfg, key))

        # Tampering operation_mode breaks MAC
        tampered = json.loads(json.dumps(cfg))
        tampered["general"]["operation_mode"] = "server"
        self.assertFalse(security.verify_config_integrity_mac(tampered, key))

    def test_rate_limiter_throttles_after_failures(self):
        rl = security.AuthRateLimiter(max_free_attempts=2, base_delay=0.2, max_delay=1.0)
        self.assertTrue(rl.check_allowed()[0])
        rl.record_failure()
        self.assertTrue(rl.check_allowed()[0])
        rl.record_failure()
        allowed, wait = rl.check_allowed()
        self.assertFalse(allowed)
        self.assertGreater(wait, 0.0)
        rl.record_success()
        self.assertTrue(rl.check_allowed()[0])


class TestConfigManager(unittest.TestCase):
    def test_corrupt_config_is_backed_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("{not valid json!!!")
            mgr = ConfigManager(tmp, registry=None)
            self.assertIsInstance(mgr.get_snapshot(), dict)
            backups = [n for n in os.listdir(tmp) if n.startswith("config.json.corrupt.")]
            self.assertEqual(len(backups), 1)

    def test_sanitize_cam_uuid_and_traversal_guard(self):
        self.assertEqual(sanitize_cam_uuid("cam_01-abc"), "cam_01-abc")
        # Traversal strings must be replaced with a safe single-segment UUID
        s1 = sanitize_cam_uuid("../../etc")
        self.assertNotIn("..", s1)
        self.assertNotIn("/", s1)
        s2 = sanitize_cam_uuid("cam/sub")
        self.assertNotIn("/", s2)

        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(tmp, registry=None)
            arch_root = os.path.abspath(mgr.get_archive_root())
            safe_dir = mgr.get_camera_archive_dir("..\\..\\Windows")
            self.assertEqual(os.path.commonpath([arch_root, os.path.abspath(safe_dir)]), arch_root)
            safe_dir2 = mgr.get_camera_archive_dir("cam-123")
            self.assertEqual(os.path.commonpath([arch_root, os.path.abspath(safe_dir2)]), arch_root)

    def test_ensure_monitor_hierarchy_breaks_cycles(self):
        cfg = {
            "camera_monitors": [{"id": "m1", "name": "M1"}],
            "camera_groups": [
                {"id": "g1", "name": "G1", "parent_id": "g2", "monitor_id": "m1"},
                {"id": "g2", "name": "G2", "parent_id": "g3", "monitor_id": "m1"},
                {"id": "g3", "name": "G3", "parent_id": "g1", "monitor_id": "m1"},
            ],
            "cameras": [{"uuid": "c1", "name": "Cam 1", "monitor_id": "m1", "group_id": "g1"}],
        }
        ensure_monitor_hierarchy(cfg)
        parent_map = {g["id"]: g["parent_id"] for g in cfg["camera_groups"]}
        # Walking from every group must reach "" without cycling
        for gid in parent_map:
            seen = set()
            cur = gid
            while cur:
                self.assertNotIn(cur, seen)
                seen.add(cur)
                cur = parent_map.get(cur, "")

    def test_password_lifecycle_and_operator_mode_save_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(tmp, registry=None)
            snap = mgr.get_snapshot()
            snap["cameras"][0]["main_source"] = "rtsp://admin:secret@192.168.1.5/ch1"
            mgr.save_data(snap)

            mgr.set_password("MySecret99")
            self.assertTrue(mgr.has_password())

            # Reloading from disk must start locked and keep sources encrypted on disk
            with open(os.path.join(tmp, "config.json"), "r", encoding="utf-8") as f:
                disk_raw = json.load(f)
            self.assertTrue(security.is_encrypted_source(disk_raw["cameras"][0]["main_source"]))

            mgr2 = ConfigManager(tmp, registry=None)
            self.assertTrue(mgr2.is_locked())
            ok, err = mgr2.unlock_with_error("wrong")
            self.assertFalse(ok)
            self.assertEqual(err, "wrong_password")

            ok, err = mgr2.unlock_with_error("MySecret99")
            self.assertTrue(ok)
            self.assertEqual(mgr2.get_cameras()[0]["main_source"], "rtsp://admin:secret@192.168.1.5/ch1")

            # Operator mode persists through save_data when password is active
            s2 = mgr2.get_snapshot()
            s2["general"]["operation_mode"] = "operator"
            s2["general"]["min_free_disk_gb"] = 3.5
            mgr2.save_data(s2)
            self.assertTrue(mgr2.is_operator_mode())
            self.assertAlmostEqual(mgr2.get_snapshot()["general"]["min_free_disk_gb"], 3.5)

            # In Operator Mode, set_language updates in-memory only and does not touch disk mtime
            cfg_path = os.path.join(tmp, "config.json")
            before_mtime = os.path.getmtime(cfg_path)
            time.sleep(0.02)
            mgr2.set_language("en")
            self.assertEqual(mgr2.get_language(), "en")
            self.assertEqual(os.path.getmtime(cfg_path), before_mtime)

    def test_save_data_rolls_back_on_write_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = ConfigManager(tmp, registry=None)
            orig_ver = mgr.get_version()
            orig_lang = mgr.get_language()
            bad_snap = mgr.get_snapshot()
            bad_snap["general"]["language"] = "en"
            with mock.patch.object(mgr, "_save_dict_atomic", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    mgr.save_data(bad_snap)
            self.assertEqual(mgr.get_version(), orig_ver)
            self.assertEqual(mgr.get_language(), orig_lang)


class TestI18nAndIOPoolAndRegistry(unittest.TestCase):
    def test_safe_translation_formatter_blocks_traversal(self):
        fmt = _SafeTranslationFormatter()
        self.assertEqual(fmt.format("Hello {name}", name="World"), "Hello World")
        with self.assertRaises(ValueError):
            fmt.format("{obj.__class__}", obj=object())
        with self.assertRaises(ValueError):
            fmt.format("{items[0]}", items=["x"])

    def test_i18n_lazy_load_and_fallback_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            lang_dir = os.path.join(tmp, "lang")
            os.makedirs(lang_dir)
            for code, name, greeting in (
                ("en", "English", "Hello {who}"),
                ("uk", "Українська", "Привіт {who}"),
                ("fr", "Français", "Bonjour {who}"),
            ):
                with open(os.path.join(lang_dir, f"{code}.json"), "w", encoding="utf-8") as f:
                    json.dump({"meta": {"code": code, "name": name, "native_name": name}, "strings": {"hi": greeting}}, f)

            lm = LanguageManager(tmp, lang_code="uk")
            # French should NOT be eagerly loaded yet (strings is None until selected)
            self.assertIsNotNone(lm._languages["uk"]["strings"])
            self.assertIsNotNone(lm._languages["en"]["strings"])
            self.assertIsNone(lm._languages["fr"]["strings"])

            # Invalid language falls back to uk
            self.assertEqual(lm.set_language("xx_invalid"), "uk")
            # Switching to fr lazy-loads it
            self.assertEqual(lm.set_language("fr"), "fr")
            self.assertIsNotNone(lm._languages["fr"]["strings"])
            self.assertEqual(lm.tr("hi", "fallback", who="Ada"), "Bonjour Ada")
            # Format traversal in translation string falls back safely without leaking attributes
            self.assertEqual(lm.tr("bad_key", "{x.__class__}", x="secret"), "{x.__class__}")

    def test_io_pool_flush_and_exception_resilience(self):
        done = []

        def _good(v):
            done.append(v)

        def _bad():
            raise RuntimeError("expected io failure")

        submit_io(_good, 1)
        submit_io(_bad)
        submit_io(_good, 2, critical=True)
        flush_io(timeout=5.0)
        self.assertEqual(sorted(done), [1, 2])

    def test_module_registry_rollback_duplicate_and_hot_reload_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_dir = os.path.join(tmp, "scripts", "modules")
            os.makedirs(mod_dir)
            m_path = os.path.join(mod_dir, "alpha.py")
            with open(m_path, "w", encoding="utf-8") as f:
                f.write(
                    "MODULE_SPEC = {'id': 'alpha', 'name': 'Alpha', 'kind': 'ai', "
                    "'default_config': {'on': True}, 'engine_class': object}\n"
                )
            helper_path = os.path.join(mod_dir, "helper_util.py")
            with open(helper_path, "w", encoding="utf-8") as f:
                f.write("VALUE = 123\n")

            reg = ModuleRegistry(tmp, allow_hot_reload=True)
            self.assertIsNotNone(reg.get_spec("alpha"))
            self.assertIn(os.path.abspath(helper_path), reg._ignored_helpers)

            # Duplicate id in second file must be rejected without clobbering alpha
            dup_path = os.path.join(mod_dir, "beta.py")
            with open(dup_path, "w", encoding="utf-8") as f:
                f.write(
                    "MODULE_SPEC = {'id': 'alpha', 'name': 'Dup', 'kind': 'ai', "
                    "'default_config': {}, 'engine_class': object}\n"
                )
            reg.scan_and_load(force=True)
            self.assertEqual(reg.get_spec("alpha")["name"], "Alpha")
            self.assertIn("beta", reg.get_errors())
            self.assertIn("Duplicate module id", reg.get_errors()["beta"]["error"])

            # Broken reload must preserve previous working alpha module
            time.sleep(0.05)
            with open(m_path, "w", encoding="utf-8") as f:
                f.write("raise RuntimeError('broken reload')\n")
            reg.scan_and_load(force=True)
            self.assertIsNotNone(reg.get_spec("alpha"))

            # Disabling hot-reload blocks check_for_updates
            reg.set_hot_reload_allowed(False)
            res = reg.check_for_updates()
            self.assertFalse(res["changed"])

    def test_archive_index_caching_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = ArchiveIndex(tmp)
            try:
                day_dir = os.path.join(tmp, "2026-01-01")
                os.makedirs(day_dir)
                p1 = os.path.join(day_dir, "a.jpg")
                with open(p1, "wb") as f:
                    f.write(b"123")

                self.assertIsNone(idx.get_cached_dir("plates", day_dir))
                idx.put_cached_dir("plates", day_dir, [{"name": "a.jpg"}])
                self.assertEqual(idx.get_cached_dir("plates", day_dir), [{"name": "a.jpg"}])

                # Mutating directory mtime invalidates cache
                time.sleep(0.05)
                p2 = os.path.join(day_dir, "b.jpg")
                with open(p2, "wb") as f:
                    f.write(b"456")
                self.assertIsNone(idx.get_cached_dir("plates", day_dir))
                idx.put_cached_dir("plates", day_dir, [{"name": "a.jpg"}, {"name": "b.jpg"}])
                self.assertEqual(len(idx.get_cached_dir("plates", day_dir)), 2)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
