import hashlib
import io
import os
import tempfile
import unittest
import zipfile

from scripts.core.hw.wheel_security import (
    merge_nvidia_and_wmi_gpus,
    safe_extract_zip_member,
    safe_resolve_zip_dest,
    validate_https_url,
    validate_pip_package_spec,
    verify_sha256_digest,
    verify_sha256_file,
)
from scripts.core import hardware_info


class TestWheelSecurity(unittest.TestCase):
    def test_validate_https_url(self):
        self.assertEqual(
            validate_https_url("https://files.pythonhosted.org/packages/foo.whl"),
            "https://files.pythonhosted.org/packages/foo.whl",
        )
        for bad in (
            "",
            "http://files.pythonhosted.org/foo.whl",
            "file:///etc/passwd",
            "https://localhost/foo.whl",
            "https://127.0.0.1/foo.whl",
        ):
            with self.assertRaises(ValueError):
                validate_https_url(bad)

    def test_validate_pip_package_spec(self):
        self.assertEqual(validate_pip_package_spec("onnxruntime-gpu==1.20.1"), "onnxruntime-gpu==1.20.1")
        for bad in ("--index-url=http://evil", "-e .", "pkg; whoami", ""):
            with self.assertRaises(ValueError):
                validate_pip_package_spec(bad)

    def test_sha256_fail_closed(self):
        data = b"anpr-wheel-payload"
        digest = hashlib.sha256(data).hexdigest()
        # Valid digest succeeds without error
        verify_sha256_digest(digest, digest, label="wheel")
        for bad in ("", "not-a-sha256", "0" * 64):
            with self.assertRaises(RuntimeError):
                verify_sha256_digest(digest, bad, label="wheel")

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sample.bin")
            with open(p, "wb") as f:
                f.write(data)
            self.assertEqual(verify_sha256_file(p, digest), digest)
            with self.assertRaises(RuntimeError):
                verify_sha256_file(p, "")
            with self.assertRaises(RuntimeError):
                verify_sha256_file(p, "f" * 64)

    def test_zip_slip_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            safe = safe_resolve_zip_dest(tmp, "onnxruntime/capi/lib.dll")
            self.assertTrue(os.path.abspath(safe).startswith(os.path.abspath(tmp)))

            for evil in (
                "../evil.dll",
                "foo/../../evil.dll",
                "/abs/evil.dll",
                "C:\\Windows\\evil.dll",
                "\\unc\\evil.dll",
            ):
                with self.assertRaises(ValueError):
                    safe_resolve_zip_dest(tmp, evil)

            # Verify safe_extract_zip_member rejects malicious ZipInfo entry inside actual zip
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("../escaped.txt", b"pwn")
                zf.writestr("ok/inside.txt", b"hello")
            buf.seek(0)
            with zipfile.ZipFile(buf, "r") as zf:
                with self.assertRaises(ValueError):
                    safe_extract_zip_member(zf, zf.getinfo("../escaped.txt"), tmp)
                out_p = safe_extract_zip_member(zf, zf.getinfo("ok/inside.txt"), tmp)
                self.assertTrue(os.path.isfile(out_p))

    def test_merge_nvidia_and_wmi_gpus(self):
        nv = [{"name": "NVIDIA GeForce RTX 4070", "vendor": "NVIDIA", "vram_total_mb": 12288}]
        wmi = [
            {"name": "NVIDIA GeForce RTX 4070", "vendor": "NVIDIA", "vram_total_mb": 4096},
            {"name": "Intel(R) UHD Graphics 770", "vendor": "Intel", "vram_total_mb": 1024},
        ]
        merged = merge_nvidia_and_wmi_gpus(nv, wmi)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["vram_total_mb"], 12288)
        self.assertEqual(merged[1]["vendor"], "Intel")


class TestHardwareInfoAndAssessor(unittest.TestCase):
    def test_check_cuda_libraries_status_has_missing_optional_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = hardware_info.check_cuda_libraries_status(tmp, allow_network=False)
            self.assertIn("missing_optional", st)
            self.assertIsInstance(st["missing_optional"], list)
            self.assertIn("ready", st)

    def test_assess_ai_modes_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_caps = {
                "gpus": [{"name": "NVIDIA GeForce RTX 3060", "vendor": "NVIDIA", "vram_total_mb": 12288}],
                "cpu_name": "Intel Core i7-12700",
                "has_nvidia_gpu": True,
                "has_amd_gpu": False,
                "has_intel_gpu": False,
                "ort_package": "onnxruntime",
                "ort_version": "1.20.0",
                "ort_providers": ["CPUExecutionProvider"],
                "ai_backends": {
                    "cpu": {"supported": True, "reason": "OK"},
                    "cuda": {"supported": False, "reason": "Missing CUDA"},
                    "directml": {"supported": False, "reason": "Missing DML"},
                    "openvino": {"supported": False, "reason": "Missing OV"},
                },
                "cuda_libraries": {"ready": False, "missing_required": ["cublas64_12.dll"], "missing_optional": []},
            }
            assessed = hardware_info.assess_ai_modes(tmp, caps=fake_caps)
            self.assertIsInstance(assessed, dict)
            modes = assessed.get("modes") or assessed
            for mode in ("cpu", "cuda", "directml", "openvino"):
                self.assertIn(mode, modes)
                self.assertIn("state", modes[mode])


if __name__ == "__main__":
    unittest.main()
