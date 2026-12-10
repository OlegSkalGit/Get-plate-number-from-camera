import unittest

from scripts.ui.archive_browser_base import ThumbLRUCache
from scripts.ui.helpers import format_geometry_str, format_pos_str
from scripts.ui.plates_window import _normalize_plate_input
from scripts.ui.settings import (
    AutosetupDialogMixin,
    CameraPagesMixin,
    GeneralPagesMixin,
    HardwarePageMixin,
    _contrast_fg_for_hex,
    _open_copy_modules_modal,
)
from scripts.ui.settings_window import SettingsWindow


class TestUIHelpersAndRefactor(unittest.TestCase):
    def test_negative_monitor_geometry_formatting(self):
        self.assertEqual(format_geometry_str(-1920, -100, 800, 600), "800x600-1920-100")
        self.assertEqual(format_geometry_str(100, -50, 640, 480), "640x480+100-50")
        self.assertEqual(format_geometry_str(0, 0, 320, 240), "320x240+0+0")
        self.assertEqual(format_pos_str(-1200, 50), "-1200+50")
        self.assertEqual(format_pos_str(-10, -20), "-10-20")

    def test_contrast_fg_for_hex(self):
        self.assertEqual(_contrast_fg_for_hex("#000000"), "#ffffff")
        self.assertEqual(_contrast_fg_for_hex("#1a1a2e"), "#ffffff")
        self.assertEqual(_contrast_fg_for_hex("#ffffff"), "#000000")
        self.assertEqual(_contrast_fg_for_hex("#00ff88"), "#000000")

    def test_thumb_lru_cache_evicts_least_recently_used(self):
        cache = ThumbLRUCache(max_items=16)
        for i in range(16):
            cache.set(f"k{i}", f"v{i}")
        # Touch k0 so it becomes most recently used; k1 should be evicted next
        self.assertEqual(cache.get("k0"), "v0")
        cache.set("k16", "v16")
        self.assertEqual(len(cache), 16)
        self.assertEqual(cache.get("k0"), "v0")
        self.assertIsNone(cache.get("k1"))
        self.assertEqual(cache.get("k16"), "v16")

    def test_plate_input_normalization(self):
        self.assertEqual(_normalize_plate_input("аа 1234 вк"), "AA1234BK")
        self.assertEqual(_normalize_plate_input("  AB-9090-CD! "), "AB9090CD")

    def test_settings_window_mixin_composition(self):
        self.assertTrue(issubclass(SettingsWindow, GeneralPagesMixin))
        self.assertTrue(issubclass(SettingsWindow, HardwarePageMixin))
        self.assertTrue(issubclass(SettingsWindow, AutosetupDialogMixin))
        self.assertTrue(issubclass(SettingsWindow, CameraPagesMixin))
        self.assertTrue(callable(_open_copy_modules_modal))


if __name__ == "__main__":
    unittest.main()
