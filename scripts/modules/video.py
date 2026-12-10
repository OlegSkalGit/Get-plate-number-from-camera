import os
import re
import sys
import time
import json
import math
import shutil
import importlib
import threading
import subprocess
from datetime import datetime
import numpy as np

from scripts.core.i18n import tr

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

try:
    import av
except ImportError:
    av = None

ALLOWED_X264_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
)

KNOWN_ENCODER_CATALOG = (
    ("copy", "copy — Direct RTSP/HTTP stream recording (0% CPU, no re-encoding)"),
    ("libx264", "libx264 — Software CPU H.264 compression (size/quality balance)"),
    ("libx265", "libx265 — Software CPU H.265 / HEVC compression (smaller size)"),
    ("h264_nvenc", "h264_nvenc — Hardware GPU NVIDIA NVENC H.264"),
    ("hevc_nvenc", "hevc_nvenc — Hardware GPU NVIDIA NVENC H.265 / HEVC"),
    ("av1_nvenc", "av1_nvenc — Hardware GPU NVIDIA NVENC AV1"),
    ("h264_qsv", "h264_qsv — Hardware Intel QuickSync H.264"),
    ("hevc_qsv", "hevc_qsv — Hardware Intel QuickSync H.265 / HEVC"),
    ("h264_amf", "h264_amf — Hardware AMD Radeon AMF H.264"),
    ("hevc_amf", "hevc_amf — Hardware AMD Radeon AMF H.265 / HEVC"),
    ("mp4v", "mp4v — Fallback OpenCV codec"),
)

BASE_CODEC_KEYS = ("copy", "libx264", "h264_nvenc", "hevc_nvenc", "h264_qsv", "h264_amf", "mp4v")

ALLOWED_VIDEO_CODECS = tuple(k for k, _ in KNOWN_ENCODER_CATALOG)

STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "tcp://", "srt://")

_CAP_LOCK = threading.Lock()
_CACHED_FFMPEG_ENCODERS = None


def _video_meta_path(video_path: str) -> str:
    return f"{os.path.splitext(str(video_path or ''))[0]}.json"


def _read_video_meta(video_path: str) -> dict:
    mpath = _video_meta_path(video_path)
    if not mpath or not os.path.exists(mpath):
        return {}
    try:
        with open(mpath, "r", encoding="utf-8") as mf:
            data = json.load(mf)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_video_meta(video_path: str, payload: dict):
    if not video_path or not isinstance(payload, dict):
        return
    mpath = _video_meta_path(video_path)
    tmp = f"{mpath}.tmp"
    try:
        os.makedirs(os.path.dirname(os.path.abspath(mpath)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8", newline="\n") as mf:
            json.dump(payload, mf, ensure_ascii=False, indent=2)
        os.replace(tmp, mpath)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def _creation_flags():
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _parse_allow_disk_write(config: dict = None, app_context: dict = None) -> bool:
    for src in (app_context, config):
        if not isinstance(src, dict):
            continue
        if "allow_disk_write" in src and src.get("allow_disk_write") is not None:
            val = src.get("allow_disk_write")
            if isinstance(val, str):
                return val.strip().lower() not in ("false", "0", "no", "off")
            return bool(val)
        mode = src.get("operation_mode")
        if mode is not None and str(mode).strip() != "":
            return str(mode).strip().lower() != "operator"
    return True


def _merge_runtime_write_cfg(flat_cfg: dict, app_context: dict = None) -> dict:
    cfg = dict(flat_cfg or {})
    allow_write = _parse_allow_disk_write(cfg, app_context)
    cfg["allow_disk_write"] = allow_write
    cfg["operation_mode"] = "server" if allow_write else "operator"
    return cfg


def _is_network_stream(source) -> bool:
    return isinstance(source, str) and source.strip().lower().startswith(STREAM_PREFIXES)


def _get_ffmpeg_exe():
    if imageio_ffmpeg is not None:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.exists(exe):
                return exe
        except Exception:
            pass
    return shutil.which("ffmpeg")


def probe_available_ffmpeg_encoders(force: bool = False) -> set:
    """Динамічно визначає перелік відеокодеків у поточному FFmpeg."""
    global _CACHED_FFMPEG_ENCODERS
    with _CAP_LOCK:
        if _CACHED_FFMPEG_ENCODERS is not None and not force:
            return set(_CACHED_FFMPEG_ENCODERS)

    found = set()
    ffmpeg_exe = _get_ffmpeg_exe()
    if ffmpeg_exe:
        try:
            res = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=_creation_flags(),
            )
            out_txt = res.stdout or ""
            for key, _ in KNOWN_ENCODER_CATALOG:
                if key in ("copy", "mp4v"):
                    continue
                if key in out_txt:
                    found.add(key)
        except Exception:
            pass

    with _CAP_LOCK:
        _CACHED_FFMPEG_ENCODERS = set(found)
    return found


def get_codec_choices() -> list:
    """Повертає актуальний список (key, label) з урахуванням оновленого FFmpeg / OpenCV."""
    detected = probe_available_ffmpeg_encoders(force=False)
    choices = []
    for key, label in KNOWN_ENCODER_CATALOG:
        if key in BASE_CODEC_KEYS or key in detected:
            choices.append((key, tr(f"mod.video.field.codec.choice.{key}", label)))
    return choices


def refresh_capabilities():
    """Перечитує cv2 / imageio_ffmpeg / av після встановлення або оновлення бібліотек."""
    global cv2, imageio_ffmpeg, av
    importlib.invalidate_caches()
    for mod_name in ("cv2", "imageio_ffmpeg", "av"):
        try:
            if mod_name in sys.modules:
                mod = importlib.reload(sys.modules[mod_name])
            else:
                mod = importlib.import_module(mod_name)
            if mod_name == "cv2":
                cv2 = mod
            elif mod_name == "imageio_ffmpeg":
                imageio_ffmpeg = mod
            else:
                av = mod
        except Exception:
            pass
    probe_available_ffmpeg_encoders(force=True)


def is_ready(base_dir: str = "") -> bool:
    return (bool(_get_ffmpeg_exe()) or av is not None) and (cv2 is not None)


def get_status_summary(base_dir: str = "") -> str:
    ffmpeg_exe = _get_ffmpeg_exe()
    if ffmpeg_exe and cv2 is not None:
        encs = probe_available_ffmpeg_encoders(force=False)
        hw = [e for e in ("h264_nvenc", "hevc_nvenc", "h264_qsv", "h264_amf") if e in encs]
        hw_str = f", HW: {', '.join(hw)}" if hw else ""
        return tr("mod.video.status.ready", "Ready (FFmpeg + copy{hw_str})", hw_str=hw_str)
    if cv2 is not None:
        return tr("mod.video.status.fallback_opencv", "Fallback mode (OpenCV mp4v only, no FFmpeg)")
    if ffmpeg_exe:
        return tr("mod.video.status.partial_copy", "Partial (FFmpeg copy only, no cv2)")
    return tr("mod.video.status.missing_deps", "Requires imageio-ffmpeg and opencv-python")


def ensure_resources(base_dir: str = "", download: bool = True, progress_cb=None) -> dict:
    """Перевіряє наявність FFmpeg та OpenCV для модуля відеозапису."""
    refresh_capabilities()
    missing = []
    if not _get_ffmpeg_exe():
        missing.append("imageio-ffmpeg (ffmpeg)")
    if cv2 is None:
        missing.append("opencv-python")
    ok = len(missing) == 0
    return {
        "ok": ok,
        "downloaded": [],
        "missing": missing,
        "message": get_status_summary(base_dir) if ok else tr(
            "mod.video.res.missing",
            "Missing video components: {items}",
            items=", ".join(missing),
        ),
    }


def recommend_settings(caps: dict, cam_cfg: dict = None, cur_mod_cfg: dict = None, active_cam_count: int = 1) -> dict:
    """
    Підбирає найоптимальніший кодек запису для камери або шаблону нових камер:
    - для мережевих RTSP/HTTP-камер з FFmpeg: 'copy' (~0% CPU/GPU);
    - для локальних файлів / вебкамер / шаблону: найкращий тестований GPU-кодек (NVENC -> QSV -> AMF) або libx264 / mp4v.
    """
    encoders = (caps or {}).get("video_encoders") or {}

    def _enc_supported(key: str) -> bool:
        if key in encoders:
            return bool((encoders.get(key) or {}).get("supported"))
        if key == "copy":
            return bool(_get_ffmpeg_exe())
        if key == "mp4v":
            return cv2 is not None
        return key in probe_available_ffmpeg_encoders(force=False)

    main_src = str((cam_cfg or {}).get("main_source") or "").strip()
    is_net = _is_network_stream(main_src) if cam_cfg is not None else False

    if is_net and _enc_supported("copy"):
        chosen = "copy"
        reason = tr("mod.video.rec_reason.copy", "direct RTSP/HTTP stream recording without re-encoding (~0% CPU)")
    elif _enc_supported("h264_nvenc"):
        chosen = "h264_nvenc"
        reason = tr("mod.video.rec_reason.nvenc", "hardware NVIDIA NVENC H.264 encoding")
    elif _enc_supported("h264_qsv"):
        chosen = "h264_qsv"
        reason = tr("mod.video.rec_reason.qsv", "hardware Intel QuickSync H.264 encoding")
    elif _enc_supported("h264_amf"):
        chosen = "h264_amf"
        reason = tr("mod.video.rec_reason.amf", "hardware AMD AMF H.264 encoding")
    elif _enc_supported("libx264"):
        chosen = "libx264"
        reason = tr("mod.video.rec_reason.libx264", "software H.264 (FFmpeg libx264)")
    else:
        chosen = "mp4v"
        reason = tr("mod.video.rec_reason.mp4v", "fallback OpenCV mp4v")

    return {
        "updates": {"codec": chosen},
        "notes": [tr("mod.video.rec_note", "Codec: {chosen} ({reason})", chosen=chosen, reason=reason)],
    }


class VideoEngine:
    """
    Автономний модуль циклічного відеозапису фрагментами заданої тривалості.
    Підтримує:
      - прямий запис RTSP-потоку без перекодування ('copy'),
      - апаратне кодування GPU ('h264_nvenc', 'hevc_nvenc', 'av1_nvenc', 'h264_qsv', 'hevc_qsv', 'h264_amf', 'hevc_amf') з fallback на 'libx264',
      - програмне кодування CPU ('libx264', 'libx265') через imageio-ffmpeg,
      - резервний OpenCV 'mp4v'.
    """
    def __init__(
        self,
        base_dir: str,
        config: dict,
        on_saved_callback=None,
        output_dir: str = None,
        source=None,
    ):
        self.base_dir = base_dir
        self.config = dict(config or {})
        self.on_saved_callback = on_saved_callback
        self.source = source

        self.video_dir = output_dir or os.path.join(self.base_dir, "video")
        self._staging_dir = os.path.join(self.video_dir, "_staging")
        self.allow_disk_write = _parse_allow_disk_write(self.config)
        if self.allow_disk_write:
            os.makedirs(self.video_dir, exist_ok=True)

        self.ffmpeg_exe = _get_ffmpeg_exe()
        if not self.ffmpeg_exe:
            print("[VideoEngine] imageio-ffmpeg / ffmpeg недоступний, fallback на OpenCV mp4v")

        self.lock = threading.Lock()
        self.is_running = False
        self.latest_frame = None
        self.latest_frame_ts = 0.0
        self.recording_allowed = self.allow_disk_write

        self.writer_thread = None
        self.finalizer_threads = []

        self.active_filepath = None
        self.finalizing_paths = set()

        self.ffmpeg_proc = None
        self.cv_writer = None
        self.segment_start_ts = 0.0
        self.segment_w = 0
        self.segment_h = 0
        self.output_w = 0
        self.output_h = 0
        self.current_day_folder = ""
        self.current_time_display = ""

        self._active_encoder_label = ""
        self._active_seg_meta = None
        self._hw_fallback_triggered = False
        self._copy_restart_requested = False
        self._mode_restart_needed = False
        self._running_direct_copy = None
        self._ai_object_present = False
        self._pyav_recording = False
        self._writer_gen = 0
        self._staging_lock = threading.Lock()

        self._reload_params()

    def _reload_params(self):
        self.ffmpeg_exe = _get_ffmpeg_exe()
        self.allow_disk_write = _parse_allow_disk_write(self.config)
        self.duration_min = max(0.05, float(self.config.get("video_duration_min", self.config.get("duration_min", 5.0))))
        self.segment_duration_sec = self.duration_min * 60.0
        self.record_only_with_objects = bool(
            self.config.get("video_record_only_with_objects", self.config.get("record_only_with_objects", False))
        )
        self.fps = max(1.0, min(60.0, float(self.config.get("video_fps", self.config.get("fps", 15.0)))))
        raw_codec = str(self.config.get("video_codec", self.config.get("codec", "libx264")) or "libx264").strip().lower()
        self.codec = raw_codec if raw_codec in ALLOWED_VIDEO_CODECS else "libx264"

        raw_preset = str(self.config.get("video_preset", self.config.get("preset", "veryfast")) or "veryfast").strip().lower()
        if raw_preset in ALLOWED_X264_PRESETS:
            self.preset = raw_preset
        else:
            self.preset = "veryfast"

        self.crf = max(0, min(51, int(round(float(self.config.get("video_crf", self.config.get("crf", 30)))))))
        self.keyframe_sec = max(0.5, min(60.0, float(self.config.get("video_keyframe_sec", self.config.get("keyframe_sec", 6.0)))))
        self.max_bitrate_kbps = max(0, int(round(float(self.config.get("video_max_bitrate_kbps", self.config.get("max_bitrate_kbps", 900))))))
        self.max_height = max(0, int(round(float(self.config.get("video_max_height", self.config.get("max_height", 0))))))
        self._hw_fallback_triggered = False

    def is_direct_copy_active(self) -> bool:
        """Чи працює зараз прямий запис потоку без декодування/перекодування."""
        return (
            self.codec == "copy"
            and (av is not None or self.ffmpeg_exe is not None)
            and _is_network_stream(self.source)
            and not self._hw_fallback_triggered
        )

    def get_active_encoder_label(self) -> str:
        with self.lock:
            return self._active_encoder_label or self.codec

    def is_currently_recording(self) -> bool:
        with self.lock:
            if not self.is_running or not self.recording_allowed or not self.allow_disk_write:
                return False
            return (self.ffmpeg_proc is not None) or (self.cv_writer is not None) or bool(self._pyav_recording)

    def update_config(self, config: dict, source=None):
        with self.lock:
            old_direct = self.is_direct_copy_active()
            old_src = self.source
            old_sig = (
                self.codec, self.preset, self.crf, self.fps,
                self.segment_duration_sec, self.keyframe_sec,
                self.max_bitrate_kbps, self.max_height, self.source, self.allow_disk_write,
                self.record_only_with_objects,
            )
            self.config = dict(config or {})
            if source is not None:
                self.source = source
            self._reload_params()
            if not self.allow_disk_write:
                self.recording_allowed = False
            new_direct = self.is_direct_copy_active()
            new_sig = (
                self.codec, self.preset, self.crf, self.fps,
                self.segment_duration_sec, self.keyframe_sec,
                self.max_bitrate_kbps, self.max_height, self.source, self.allow_disk_write,
                self.record_only_with_objects,
            )
            if old_sig != new_sig and self.is_running:
                self._copy_restart_requested = True
            if (old_direct != new_direct) or (old_src != self.source):
                self._mode_restart_needed = True

    def start(self):
        """Запуск фонового потоку запису відео."""
        old_thread = None
        with self.lock:
            if not self.allow_disk_write:
                self.recording_allowed = False
                return
            if self.is_running:
                return
            if self.writer_thread is not None and self.writer_thread.is_alive():
                old_thread = self.writer_thread

        if old_thread is not None:
            old_thread.join(timeout=8.5)

        with self.lock:
            if not self.allow_disk_write:
                self.recording_allowed = False
                return
            if self.is_running:
                return
            self.is_running = True
            self._writer_gen += 1
            my_gen = self._writer_gen
            self.latest_frame = None
            self.latest_frame_ts = 0.0
            self._hw_fallback_triggered = False
            self._copy_restart_requested = False
            self._mode_restart_needed = False
            self._running_direct_copy = self.is_direct_copy_active()
            self.writer_thread = threading.Thread(target=self._run_dispatcher, args=(my_gen,), daemon=True)
            self.writer_thread.start()

    def _run_dispatcher(self, my_gen: int):
        """Зовнішній диспетчер режимів (замість взаємної рекурсії _direct_copy_loop <-> _writer_loop)."""
        try:
            while True:
                with self.lock:
                    if (not self.is_running) or (not self.allow_disk_write) or (self._writer_gen != my_gen):
                        break
                    use_copy = self.is_direct_copy_active()
                    self._running_direct_copy = use_copy
                if use_copy:
                    self._direct_copy_loop(my_gen)
                else:
                    self._writer_loop(my_gen)
        finally:
            with self.lock:
                if self._writer_gen == my_gen:
                    self.is_running = False
                    self._running_direct_copy = None

    def stop(self, wait: bool = True):
        """Зупинка запису та коректне закриття активного відеофрагмента."""
        with self.lock:
            self.is_running = False
            self._writer_gen += 1
            w_thread = self.writer_thread

        if wait and w_thread is not None and w_thread.is_alive():
            w_thread.join(timeout=8.5)
            with self.lock:
                if self.writer_thread is w_thread:
                    self.writer_thread = None

        if wait:
            with self.lock:
                f_threads = [t for t in self.finalizer_threads if t.is_alive()]
            for t in f_threads:
                t.join(timeout=10.0)

    def restart_if_mode_changed(self):
        """Перезапускає воркер ЛИШЕ при реальній зміні режиму ('copy' <-> покадрове кодування) або джерела."""
        with self.lock:
            was_running = self.is_running
            allow_write = self.allow_disk_write
            need_restart = bool(self._mode_restart_needed) or (
                self._running_direct_copy is not None and self._running_direct_copy != self.is_direct_copy_active()
            )
            if need_restart:
                self._mode_restart_needed = False
        if was_running and need_restart:
            self.stop(wait=True)
            if allow_write:
                self.start()

    def set_ai_object_present(self, present: bool):
        """Оновлює стан наявності об'єкта від AI (потрібно для record_only_with_objects у режимі copy)."""
        with self.lock:
            self._ai_object_present = bool(present)

    def push_frame(self, clean_frame: np.ndarray, allowed: bool = True, frame_ts: float = None, ai_object_present: bool = None):
        """Передача чистого кадру (без рамок детекції) у буфер запису."""
        if clean_frame is None:
            return
        ts_val = float(frame_ts) if (frame_ts is not None and float(frame_ts) > 0) else time.time()
        with self.lock:
            eff_allowed = bool(allowed) and bool(self.allow_disk_write)
            self.recording_allowed = eff_allowed
            if ai_object_present is not None:
                self._ai_object_present = bool(ai_object_present)
            if eff_allowed and not self.is_direct_copy_active():
                self.latest_frame = clean_frame
                self.latest_frame_ts = ts_val

    def set_allowed(self, allowed: bool):
        """Оновлення дозволу запису (наприклад, за межами дат або пауза)."""
        with self.lock:
            self.recording_allowed = bool(allowed) and bool(self.allow_disk_write)

    def is_file_busy(self, fpath: str) -> bool:
        """Перевірка, чи файл (або його .json sidecar) ще записується чи фіналізується."""
        norm = os.path.normcase(os.path.normpath(os.path.abspath(fpath)))
        staging_norm = os.path.normcase(os.path.normpath(os.path.abspath(self._staging_dir)))
        if norm == staging_norm or norm.startswith(staging_norm + os.sep):
            return True
        with self.lock:
            if self.active_filepath:
                act_norm = os.path.normcase(os.path.normpath(os.path.abspath(self.active_filepath)))
                act_meta = os.path.normcase(os.path.normpath(os.path.abspath(_video_meta_path(self.active_filepath))))
                if norm == act_norm or norm == act_meta:
                    return True
            for fin_p in self.finalizing_paths:
                fn = os.path.normcase(os.path.normpath(os.path.abspath(fin_p)))
                fm = os.path.normcase(os.path.normpath(os.path.abspath(_video_meta_path(fin_p))))
                if norm == fn or norm == fm:
                    return True
        return False

    def _spawn_finalizer_thread(self, target):
        t = threading.Thread(target=target, daemon=True)
        with self.lock:
            self.finalizer_threads = [ft for ft in self.finalizer_threads if ft.is_alive()]
            self.finalizer_threads.append(t)
        t.start()
        return t

    # ------------------------------------------------------------------
    #  1. Режим прямого копіювання RTSP/URL потоку ('copy') без перекодування
    # ------------------------------------------------------------------
    def _flush_staging_files(self, exclude_path: str = None):
        with self._staging_lock:
            if not os.path.isdir(self._staging_dir):
                return
            try:
                names = sorted(os.listdir(self._staging_dir))
            except Exception:
                return
            for fname in names:
                if not fname.lower().endswith(".mp4"):
                    continue
                src = os.path.join(self._staging_dir, fname)
                if exclude_path and os.path.normpath(src) == os.path.normpath(exclude_path):
                    continue
                self._finalize_copied_segment_locked(src)

    def _finalize_copied_segment(self, src_path: str, close_ts: float = None, prev_close_ts: float = None):
        with self._staging_lock:
            self._finalize_copied_segment_locked(src_path, close_ts=close_ts, prev_close_ts=prev_close_ts)

    def _finalize_copied_segment_locked(self, src_path: str, close_ts: float = None, prev_close_ts: float = None):
        if not self.allow_disk_write:
            return
        if not src_path or not os.path.exists(src_path):
            return
        try:
            st_src = os.stat(src_path)
            size_bytes = st_src.st_size
            ctime_ts = float(getattr(st_src, "st_ctime", 0.0) or 0.0)
        except Exception:
            return
        if size_bytes < 1024:
            try:
                os.remove(src_path)
            except Exception:
                pass
            return

        base = os.path.basename(src_path)
        stem, ext = os.path.splitext(base)
        if "_" in stem and len(stem.split("_")[0]) == 10:
            day_folder, time_prefix = stem.split("_", 1)
        else:
            now_dt = datetime.now()
            day_folder = now_dt.strftime("%Y-%m-%d")
            time_prefix = now_dt.strftime("%H-%M-%S")

        day_dir = os.path.join(self.video_dir, day_folder)
        os.makedirs(day_dir, exist_ok=True)
        dest_path = os.path.join(day_dir, f"{time_prefix}{ext}")
        idx = 1
        while os.path.exists(dest_path):
            dest_path = os.path.join(day_dir, f"{time_prefix}_{idx}{ext}")
            idx += 1

        try:
            shutil.move(src_path, dest_path)
        except Exception as e:
            print(f"[VideoEngine Copy Move Error]: {e}")
            return

        try:
            st_dest = os.stat(dest_path)
            m_bits = time_prefix.split("_")[0].split("-")
            if len(m_bits) >= 3:
                fn_ts = float(datetime.strptime(f"{day_folder} {m_bits[0]}:{m_bits[1]}:{m_bits[2]}", "%Y-%m-%d %H:%M:%S").timestamp())
            else:
                fn_ts = float(ctime_ts or st_dest.st_mtime)
            dur_sec, fps_val = _probe_video_info(dest_path, st_dest.st_size, st_dest.st_mtime_ns, fn_ts, float(st_dest.st_mtime))
            start_ts = fn_ts
            cands = []
            if close_ts is not None and dur_sec > 0.1:
                cands.append(float(close_ts) - float(dur_sec))
            if prev_close_ts is not None:
                cands.append(float(prev_close_ts))
            if ctime_ts > 0.0:
                cands.append(float(ctime_ts))
            for cand in cands:
                if (fn_ts - 0.5) <= cand <= (fn_ts + 3.0):
                    start_ts = float(cand)
                    break
            meta_payload = {
                "start_ts": float(start_ts),
                "end_ts": float(start_ts + dur_sec) if dur_sec > 0 else float(close_ts or fn_ts),
                "duration_sec": float(dur_sec),
                "fps": float(fps_val),
                "codec": "copy",
                "finalized": True,
            }
            _write_video_meta(dest_path, meta_payload)
        except Exception:
            pass

        time_display = time_prefix.replace("-", ":")
        print(f"[ВІДЕОЗАПИС COPY ЗБЕРЕЖЕНО] {dest_path}")
        if self.on_saved_callback:
            try:
                self.on_saved_callback(day_folder, time_display, os.path.basename(dest_path), dest_path)
            except Exception:
                pass

    def _direct_copy_pyav_session(self, src_url: str, seg_sec: float) -> bool:
        """
        Прямий ремуксинг RTSP/HTTP -> фрагментований MP4 у поточному процесі через PyAV (~10–25 МБ RAM
        замість запуску окремого процесу ffmpeg.exe на кожну камеру). Повертає False, якщо потрібно
        відкотитися на зовнішній ffmpeg.
        """
        if av is None:
            return False

        in_opts = {
            "probesize": "327680",
            "analyzeduration": "500000",
            "fflags": "nobuffer+discardcorrupt",
        }
        if src_url.lower().startswith(("rtsp://", "rtsps://")):
            in_opts["rtsp_transport"] = "tcp"

        in_container = None
        out_container = None
        seg_path = None
        seg_open_ts = 0.0
        seg_day = ""
        prev_close = None
        wrote_any = False

        try:
            try:
                in_container = av.open(src_url, options=in_opts, timeout=8.0)
            except Exception as conn_err:
                print(f"[VideoEngine PyAV Reconnect]: {conn_err}")
                time.sleep(1.5)
                return True

            in_vstream = next((s for s in in_container.streams if s.type == "video"), None)
            if in_vstream is None:
                return False

            def _open_new_seg():
                nonlocal out_container, seg_path, seg_open_ts, seg_day
                dt_now = datetime.now()
                seg_day = dt_now.strftime("%Y-%m-%d")
                seg_name = dt_now.strftime("%Y-%m-%d_%H-%M-%S.mp4")
                candidate = os.path.join(self._staging_dir, seg_name)
                if os.path.exists(candidate):
                    candidate = os.path.join(self._staging_dir, dt_now.strftime("%Y-%m-%d_%H-%M-%S") + f"_{int((time.time() % 1) * 1000):03d}.mp4")
                seg_path = candidate
                oc = av.open(
                    seg_path,
                    mode="w",
                    format="mp4",
                    options={"movflags": "+frag_keyframe+empty_moov+default_base_moof"},
                )
                os_tr = oc.add_stream_from_template(in_vstream)
                os_tr.time_base = in_vstream.time_base
                out_container = oc
                seg_open_ts = time.time()
                return os_tr

            def _close_cur_seg(async_finalize: bool = True):
                nonlocal out_container, seg_path, prev_close
                if out_container is None:
                    return
                cur_oc = out_container
                cur_path = seg_path
                out_container = None
                seg_path = None
                try:
                    cur_oc.close()
                except Exception:
                    pass
                if cur_path and os.path.isfile(cur_path):
                    close_now = time.time()
                    prev_ts_snap = prev_close
                    prev_close = close_now
                    if async_finalize:
                        self._spawn_finalizer_thread(
                            lambda p=cur_path, ct=close_now, pt=prev_ts_snap: self._finalize_copied_segment(
                                p, close_ts=ct, prev_close_ts=pt
                            )
                        )
                    else:
                        self._finalize_copied_segment(cur_path, close_ts=close_now, prev_close_ts=prev_ts_snap)

            out_stream = None
            base_dts = None
            last_dts = -1
            wait_kf_since = time.time()

            with self.lock:
                self._pyav_recording = True
                self._active_encoder_label = "copy"
            print(f"[ВІДЕОЗАПИС COPY/PyAV СТАРТ] {src_url} (сегмент {self.duration_min:g} хв)")

            for packet in in_container.demux(in_vstream):
                with self.lock:
                    r_now = self.is_running
                    a_now = self.recording_allowed
                    w_now = self.allow_disk_write
                    only_obj_now = self.record_only_with_objects
                    obj_present_now = self._ai_object_present
                    rst_now = self._copy_restart_requested
                    codec_now = self.codec
                    seg_sec_now = max(3.0, float(self.segment_duration_sec))

                if (not r_now) or (not a_now) or (not w_now) or (only_obj_now and not obj_present_now) or rst_now or (codec_now != "copy"):
                    break

                if packet.dts is None and packet.pts is None:
                    continue

                now_t = time.time()
                today_s = datetime.now().strftime("%Y-%m-%d")
                is_kf = bool(getattr(packet, "is_keyframe", False))
                if out_container is None:
                    # Чекаємо перший ключовий кадр (IDR), щоб сегмент не починався з пошкоджених P/B-кадрів
                    if (not is_kf) and (now_t - wait_kf_since) < 6.0:
                        continue
                    out_stream = _open_new_seg()
                    base_dts = None
                    last_dts = -1
                else:
                    elapsed_seg = now_t - seg_open_ts
                    need_split = (
                        (elapsed_seg >= seg_sec_now and is_kf)
                        or (today_s != seg_day and is_kf)
                        or (elapsed_seg >= (seg_sec_now + 15.0))
                        or (today_s != seg_day and elapsed_seg >= 15.0)
                    )
                    if need_split:
                        _close_cur_seg(async_finalize=True)
                        out_stream = _open_new_seg()
                        base_dts = None
                        last_dts = -1

                raw_dts = packet.dts if packet.dts is not None else packet.pts
                raw_pts = packet.pts if packet.pts is not None else raw_dts
                if base_dts is None:
                    base_dts = raw_dts
                rel_dts = max(0, int(raw_dts - base_dts))
                if rel_dts <= last_dts:
                    rel_dts = last_dts + 1
                rel_pts = max(rel_dts, int(raw_pts - base_dts))
                last_dts = rel_dts

                packet.dts = rel_dts
                packet.pts = rel_pts
                packet.stream = out_stream
                out_container.mux(packet)
                wrote_any = True

            _close_cur_seg(async_finalize=False)
            return True
        except Exception as e:
            if not wrote_any:
                print(f"[VideoEngine PyAV Copy Fallback -> ffmpeg]: {e}")
                return False
            print(f"[VideoEngine PyAV Copy Stream Ended]: {e}")
            return True
        finally:
            try:
                if out_container is not None:
                    out_container.close()
            except Exception:
                pass
            if seg_path and os.path.isfile(seg_path):
                try:
                    self._finalize_copied_segment(seg_path, close_ts=time.time(), prev_close_ts=prev_close)
                except Exception:
                    pass
            try:
                if in_container is not None:
                    in_container.close()
            except Exception:
                pass
            with self.lock:
                self._pyav_recording = False
                self._active_encoder_label = ""

    def _direct_copy_loop(self, my_gen: int):
        with self.lock:
            allow_write_init = self.allow_disk_write
        if not allow_write_init:
            return
        os.makedirs(self._staging_dir, exist_ok=True)
        self._flush_staging_files()
        creationflags = _creation_flags()
        pyav_disabled = False

        try:
            while True:
                with self.lock:
                    running = self.is_running and (self._writer_gen == my_gen)
                    allowed = self.recording_allowed
                    allow_write = self.allow_disk_write
                    only_obj = self.record_only_with_objects
                    obj_present = self._ai_object_present
                    src_url = str(self.source or "").strip()
                    seg_sec = max(3.0, float(self.segment_duration_sec))
                    codec_now = self.codec
                    self._copy_restart_requested = False

                if not running or not allow_write:
                    break
                if codec_now != "copy" or not _is_network_stream(src_url) or (av is None and not self.ffmpeg_exe):
                    break
                if not allowed or (only_obj and not obj_present):
                    time.sleep(0.25)
                    continue

                if av is not None and not pyav_disabled:
                    ok_pyav = self._direct_copy_pyav_session(src_url, seg_sec)
                    self._flush_staging_files()
                    if ok_pyav:
                        with self.lock:
                            still_run = self.is_running and (self._writer_gen == my_gen)
                            still_copy = (self.codec == "copy")
                        if not still_run or not still_copy:
                            break
                        time.sleep(0.5)
                        continue
                    pyav_disabled = True
                    if not self.ffmpeg_exe:
                        time.sleep(1.0)
                        continue

                out_pattern = os.path.join(self._staging_dir, "%Y-%m-%d_%H-%M-%S.mp4")
                cmd = [
                    self.ffmpeg_exe, "-y",
                    "-probesize", "327680",
                    "-analyzeduration", "500000",
                    "-fflags", "+nobuffer+discardcorrupt",
                ]
                if src_url.lower().startswith(("rtsp://", "rtsps://")):
                    cmd.extend(["-rtsp_transport", "tcp"])
                cmd.extend([
                    "-i", src_url,
                    "-an", "-sn", "-dn",
                    "-c:v", "copy",
                    "-f", "segment",
                    "-segment_time", f"{seg_sec:.2f}",
                    "-reset_timestamps", "1",
                    "-segment_format", "mp4",
                    "-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof",
                    "-segment_list", "pipe:1",
                    "-segment_list_type", "flat",
                    "-strftime", "1",
                    out_pattern,
                ])

                proc = None
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=creationflags,
                    )
                    with self.lock:
                        self.ffmpeg_proc = proc
                        self._active_encoder_label = "copy"
                    print(f"[ВІДЕОЗАПИС COPY СТАРТ] {src_url} (сегмент {self.duration_min:g} хв)")
                except Exception as e:
                    print(f"[VideoEngine Copy Launch Error]: {e}")
                    time.sleep(2.0)
                    continue

                start_ts = time.time()

                def _read_stdout():
                    prev_close = None
                    try:
                        for line in proc.stdout:
                            clean_line = line.strip()
                            if clean_line:
                                close_now = time.time()
                                seg_path = (
                                    clean_line
                                    if os.path.isabs(clean_line)
                                    else os.path.join(self._staging_dir, clean_line)
                                )
                                self._finalize_copied_segment(seg_path, close_ts=close_now, prev_close_ts=prev_close)
                                prev_close = close_now
                    except Exception:
                        pass

                reader_t = threading.Thread(target=_read_stdout, daemon=True)
                reader_t.start()

                while proc.poll() is None:
                    with self.lock:
                        r_now = self.is_running
                        a_now = self.recording_allowed
                        w_now = self.allow_disk_write
                        only_obj_now = self.record_only_with_objects
                        obj_present_now = self._ai_object_present
                        rst_now = self._copy_restart_requested
                        codec_now = self.codec
                    if (not r_now) or (not a_now) or (not w_now) or (only_obj_now and not obj_present_now) or rst_now or (codec_now != "copy"):
                        try:
                            if proc.stdin:
                                proc.stdin.write("q\n")
                                proc.stdin.flush()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=4.0)
                        except Exception:
                            try:
                                proc.terminate()
                                proc.wait(timeout=2.0)
                            except Exception:
                                try:
                                    proc.kill()
                                except Exception:
                                    pass
                        break
                    time.sleep(0.25)

                reader_t.join(timeout=5.0)
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                with self.lock:
                    if self.ffmpeg_proc is proc:
                        self.ffmpeg_proc = None
                    self._active_encoder_label = ""

                self._flush_staging_files()

                with self.lock:
                    still_running = self.is_running and (self._writer_gen == my_gen)
                    still_allow = self.allow_disk_write
                    cur_codec = self.codec

                if not still_running or not still_allow or cur_codec != "copy":
                    break

                if (time.time() - start_ts) < 1.5:
                    time.sleep(2.0)
                else:
                    time.sleep(1.0)
        finally:
            self._flush_staging_files()

    # ------------------------------------------------------------------
    #  2. Покадрове кодування (GPU NVENC/QSV/AMF або CPU libx264/libx265 / mp4v)
    # ------------------------------------------------------------------
    def _build_ffmpeg_encoder_args(self, codec_name: str, even_w: int, even_h: int, out_w: int, out_h: int):
        gop_frames = max(1, int(round(self.fps * self.keyframe_sec)))
        args = []

        if codec_name in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
            nv_preset_map = {
                "ultrafast": "p1",
                "superfast": "p2",
                "veryfast": "p3",
                "faster": "p4",
                "fast": "p4",
                "medium": "p5",
                "slow": "p6",
                "slower": "p7",
                "veryslow": "p7",
            }
            nv_preset = nv_preset_map.get(self.preset, "p3")
            args.extend([
                "-vcodec", codec_name,
                "-preset", nv_preset,
                "-rc", "vbr",
                "-cq", str(self.crf),
                "-b:v", "0",
                "-g", str(gop_frames),
            ])
        elif codec_name in ("h264_qsv", "hevc_qsv"):
            qsv_preset = "veryfast" if self.preset in ("ultrafast", "superfast", "veryfast") else "medium"
            args.extend([
                "-vcodec", codec_name,
                "-preset", qsv_preset,
                "-global_quality", str(self.crf),
                "-g", str(gop_frames),
            ])
        elif codec_name in ("h264_amf", "hevc_amf"):
            amf_quality = "speed" if self.preset in ("ultrafast", "superfast", "veryfast", "faster") else "balanced"
            args.extend([
                "-vcodec", codec_name,
                "-quality", amf_quality,
                "-rc", "cqp",
                "-qp_i", str(self.crf),
                "-qp_p", str(self.crf),
                "-g", str(gop_frames),
            ])
        elif codec_name == "libx265":
            cpu_threads = max(1, min(2, (os.cpu_count() or 4) // 4))
            args.extend([
                "-vcodec", "libx265",
                "-preset", self.preset,
                "-crf", str(self.crf),
                "-g", str(gop_frames),
                "-threads", str(cpu_threads),
            ])
        else:
            cpu_threads = max(1, min(2, (os.cpu_count() or 4) // 4))
            args.extend([
                "-vcodec", "libx264",
                "-preset", self.preset,
                "-crf", str(self.crf),
                "-g", str(gop_frames),
                "-threads", str(cpu_threads),
            ])

        if self.max_bitrate_kbps > 0 and codec_name not in ("h264_amf", "hevc_amf"):
            args.extend([
                "-maxrate", f"{self.max_bitrate_kbps}k",
                "-bufsize", f"{self.max_bitrate_kbps * 2}k",
            ])
        if (out_w, out_h) != (even_w, even_h) and cv2 is None:
            args.extend(["-vf", f"scale={out_w}:{out_h}"])
        pix_fmt = "nv12" if codec_name in ("h264_qsv", "hevc_qsv") else "yuv420p"
        args.extend([
            "-pix_fmt", pix_fmt,
            "-movflags", "+faststart",
        ])
        return args

    def _open_segment(self, width: int, height: int):
        if not self.allow_disk_write:
            return False
        even_w = width - (width % 2)
        even_h = height - (height % 2)
        if even_w < 16 or even_h < 16:
            return False

        out_w, out_h = even_w, even_h
        if self.max_height > 0 and even_h > self.max_height:
            out_h = max(16, self.max_height - (self.max_height % 2))
            scaled_w = int(round(even_w * (out_h / float(even_h))))
            out_w = max(16, scaled_w - (scaled_w % 2))

        now_dt = datetime.now()
        day_folder = now_dt.strftime("%Y-%m-%d")
        time_prefix = now_dt.strftime("%H-%M-%S")
        time_display = now_dt.strftime("%H:%M:%S")

        day_dir = os.path.join(self.video_dir, day_folder)
        os.makedirs(day_dir, exist_ok=True)

        out_path = os.path.join(day_dir, f"{time_prefix}.mp4")
        idx = 1
        while os.path.exists(out_path):
            out_path = os.path.join(day_dir, f"{time_prefix}_{idx}.mp4")
            idx += 1

        target_codec = "libx264" if (self.codec == "copy" or self._hw_fallback_triggered) else self.codec
        use_ffmpeg = (self.ffmpeg_exe is not None) and ("mp4v" not in target_codec)
        used_label = "mp4v"

        if use_ffmpeg:
            creationflags = _creation_flags()
            codecs_to_try = [target_codec]
            if target_codec != "libx264":
                codecs_to_try.append("libx264")

            opened = False
            in_w, in_h = (out_w, out_h) if cv2 is not None else (even_w, even_h)
            for enc in codecs_to_try:
                cmd = [
                    self.ffmpeg_exe,
                    "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{in_w}x{in_h}",
                    "-r", f"{self.fps:.3f}",
                    "-i", "-",
                    "-an",
                ]
                cmd.extend(self._build_ffmpeg_encoder_args(enc, in_w, in_h, out_w, out_h))
                cmd.append(out_path)
                proc = None
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    time.sleep(0.08)
                    if proc.poll() is not None:
                        rc = proc.returncode
                        if proc.stdin:
                            try:
                                proc.stdin.close()
                            except Exception:
                                pass
                        raise RuntimeError(f"encoder {enc} exited with code {rc}")
                    with self.lock:
                        self.ffmpeg_proc = proc
                        self.cv_writer = None
                        if enc != target_codec:
                            self._hw_fallback_triggered = True
                    used_label = enc
                    opened = True
                    break
                except Exception as e:
                    print(f"[VideoEngine] Не вдалося запустити '{enc}' ({e}), пробуємо резерв")
                    if proc is not None:
                        try:
                            if proc.stdin:
                                proc.stdin.close()
                        except Exception:
                            pass
                        try:
                            if proc.poll() is None:
                                proc.kill()
                        except Exception:
                            pass
                    with self.lock:
                        self.ffmpeg_proc = None
            if not opened:
                use_ffmpeg = False

        if not use_ffmpeg:
            if cv2 is None:
                print("[VideoEngine] OpenCV недоступний для резервного mp4v запису")
                return False
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, self.fps, (out_w, out_h))
            if not writer.isOpened():
                print(f"[VideoEngine] Не вдалося відкрити VideoWriter для {out_path}")
                return False
            with self.lock:
                self.cv_writer = writer
                self.ffmpeg_proc = None
            used_label = "mp4v"

        with self.lock:
            self.active_filepath = out_path
            self._active_encoder_label = used_label
        self.segment_start_ts = time.time()
        self.segment_w = even_w
        self.segment_h = even_h
        self.output_w = out_w
        self.output_h = out_h
        self.current_day_folder = day_folder
        self.current_time_display = time_display

        res_info = f"{out_w}x{out_h}" if (out_w, out_h) == (even_w, even_h) else f"{even_w}x{even_h}->{out_w}x{out_h}"
        print(f"[ВІДЕОЗАПИС СТАРТ] {out_path} ({res_info} @ {self.fps:g} fps, {used_label})")
        return True

    def _close_segment_async(self, block: bool = False, meta_info: dict = None):
        with self.lock:
            proc = self.ffmpeg_proc
            writer = self.cv_writer
            fpath = self.active_filepath
            self.ffmpeg_proc = None
            self.cv_writer = None
            self.active_filepath = None
            self._active_encoder_label = ""
            meta_snap = dict(meta_info or self._active_seg_meta or {})
            self._active_seg_meta = None
            if (proc is not None or writer is not None) and fpath:
                self.finalizing_paths.add(os.path.normpath(fpath))
        day_folder = self.current_day_folder
        time_display = self.current_time_display
        seg_start_fallback = float(self.segment_start_ts or 0.0)
        default_fps = float(self.fps or 15.0)

        if proc is None and writer is None:
            return

        def _finalize():
            try:
                if proc is not None:
                    try:
                        if proc.stdin:
                            proc.stdin.flush()
                            proc.stdin.close()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                if writer is not None:
                    try:
                        writer.release()
                    except Exception:
                        pass
            finally:
                if fpath:
                    try:
                        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
                            st_fin = os.stat(fpath)
                            start_ts_fin = float(meta_snap.get("start_ts") or seg_start_fallback or st_fin.st_mtime)
                            fps_hint = float(meta_snap.get("fps") or default_fps or 15.0)
                            frames_meta = int(meta_snap.get("frames") or 0)
                            probed_dur, probed_fps = _probe_video_info(
                                fpath,
                                st_fin.st_size,
                                st_fin.st_mtime_ns,
                                start_ts_fin,
                                float(st_fin.st_mtime),
                            )
                            final_fps = float(probed_fps) if probed_fps > 0.1 else fps_hint
                            if probed_dur > 0.1:
                                final_dur = float(probed_dur)
                            elif frames_meta > 0 and final_fps > 0.1:
                                final_dur = float(frames_meta) / float(final_fps)
                            else:
                                final_dur = max(0.5, float(st_fin.st_mtime) - start_ts_fin)
                            _write_video_meta(fpath, {
                                "start_ts": float(start_ts_fin),
                                "end_ts": float(start_ts_fin + final_dur),
                                "duration_sec": float(final_dur),
                                "fps": float(final_fps),
                                "frames": int(frames_meta),
                                "codec": str(meta_snap.get("codec") or ""),
                                "finalized": True,
                            })
                    except Exception:
                        pass
                    norm = os.path.normpath(fpath)
                    with self.lock:
                        self.finalizing_paths.discard(norm)
                    if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
                        print(f"[ВІДЕОЗАПИС ЗБЕРЕЖЕНО] {fpath}")
                        if self.on_saved_callback:
                            try:
                                self.on_saved_callback(day_folder, time_display, os.path.basename(fpath), fpath)
                            except Exception:
                                pass

        if block:
            _finalize()
        else:
            t = threading.Thread(target=_finalize, daemon=True)
            with self.lock:
                self.finalizer_threads = [ft for ft in self.finalizer_threads if ft.is_alive()]
                self.finalizer_threads.append(t)
            t.start()

    def _writer_loop(self, my_gen: int):
        with self.lock:
            seg_fps = max(1.0, float(self.fps))
        interval = 1.0 / seg_fps
        seg_perf0 = time.perf_counter()
        seg_frames_written = 0
        write_fail_streak = 0
        last_src_frame = None
        last_out_buf = None
        last_cv_frame = None
        prev_out_buf = None
        prev_cv_frame = None
        seg_meta_cur = None

        try:
            while True:
                with self.lock:
                    running = self.is_running and (self._writer_gen == my_gen)
                    allowed = self.recording_allowed
                    allow_write = self.allow_disk_write
                    only_obj = self.record_only_with_objects
                    obj_present = self._ai_object_present
                    seg_dur_sec = float(self.segment_duration_sec)
                    cfg_fps = float(self.fps)
                    direct_copy_now = self.is_direct_copy_active()
                    frame = self.latest_frame
                    frame_ts = self.latest_frame_ts
                    restart_req = self._copy_restart_requested
                    self._copy_restart_requested = False

                if not running or not allow_write:
                    break

                if direct_copy_now:
                    self._close_segment_async(block=True, meta_info=dict(seg_meta_cur) if seg_meta_cur else None)
                    seg_meta_cur = None
                    return

                now_wall = time.time()
                if (
                    not allowed
                    or (only_obj and not obj_present)
                    or frame is None
                    or (now_wall - frame_ts) > 3.0
                ):
                    if self.ffmpeg_proc is not None or self.cv_writer is not None:
                        self._close_segment_async(block=False, meta_info=dict(seg_meta_cur) if seg_meta_cur else None)
                    seg_meta_cur = None
                    seg_frames_written = 0
                    last_src_frame = None
                    last_out_buf = None
                    last_cv_frame = None
                    prev_out_buf = None
                    prev_cv_frame = None
                    time.sleep(0.1)
                    continue

                fh, fw = frame.shape[:2]
                even_w = fw - (fw % 2)
                even_h = fh - (fh % 2)
                today_str = datetime.now().strftime("%Y-%m-%d")

                dur_by_frames = (seg_frames_written / seg_fps) if seg_frames_written > 0 else 0.0
                need_rotate = (
                    restart_req
                    or (self.ffmpeg_proc is None and self.cv_writer is None)
                    or (even_w != self.segment_w or even_h != self.segment_h)
                    or (dur_by_frames >= seg_dur_sec)
                    or ((now_wall - self.segment_start_ts) >= (seg_dur_sec + 2.0))
                    or (today_str != self.current_day_folder)
                )

                if need_rotate:
                    if self.ffmpeg_proc is not None or self.cv_writer is not None:
                        self._close_segment_async(block=False, meta_info=dict(seg_meta_cur) if seg_meta_cur else None)
                    seg_meta_cur = None
                    if not self._open_segment(fw, fh):
                        time.sleep(0.5)
                        continue
                    with self.lock:
                        fresh_fr = self.latest_frame
                        fresh_ts = self.latest_frame_ts
                    if fresh_fr is not None:
                        fh2, fw2 = fresh_fr.shape[:2]
                        if (fw2 - (fw2 % 2), fh2 - (fh2 % 2)) == (self.segment_w, self.segment_h):
                            frame = fresh_fr
                            frame_ts = fresh_ts
                    now_wall = time.time()
                    seg_wall0 = (
                        float(frame_ts)
                        if (frame_ts and 0.0 <= (now_wall - float(frame_ts)) <= 0.5)
                        else now_wall
                    )
                    age0 = max(0.0, min(0.5, now_wall - seg_wall0))
                    seg_perf0 = time.perf_counter() - age0
                    seg_frames_written = 0
                    last_src_frame = None
                    last_out_buf = None
                    last_cv_frame = None
                    prev_out_buf = None
                    prev_cv_frame = None
                    self.segment_start_ts = seg_wall0
                    seg_fps = max(1.0, float(self.fps))
                    interval = 1.0 / seg_fps
                    seg_meta_cur = {
                        "start_ts": float(seg_wall0),
                        "fps": float(seg_fps),
                        "frames": 0,
                        "codec": self._active_encoder_label,
                        "finalized": False,
                    }
                    with self.lock:
                        self._active_seg_meta = seg_meta_cur
                    _write_video_meta(self.active_filepath, dict(seg_meta_cur))

                elapsed = max(0.0, time.perf_counter() - seg_perf0)
                target_frames_now = 1 + int(elapsed * seg_fps)
                need_n = max(1, target_frames_now - seg_frames_written)
                stall_limit = max(15, int(round(seg_fps * 15.0)))
                if need_n > stall_limit:
                    seg_perf0 = time.perf_counter() - (seg_frames_written * interval)
                    write_n = 1
                else:
                    write_n = min(need_n, max(2, int(round(seg_fps * 2.0))))

                write_ok = True
                if self.ffmpeg_proc is not None:
                    try:
                        if frame is not last_src_frame or last_out_buf is None:
                            frame_to_write = frame[:self.segment_h, :self.segment_w]
                            out_frame = frame_to_write
                            if cv2 is not None and (self.output_w, self.output_h) != (self.segment_w, self.segment_h):
                                out_frame = cv2.resize(frame_to_write, (self.output_w, self.output_h), interpolation=cv2.INTER_AREA)
                            last_out_buf = np.ascontiguousarray(out_frame)
                            last_src_frame = frame
                        dup_buf = prev_out_buf if prev_out_buf is not None else last_out_buf
                        mv_dup = memoryview(dup_buf) if write_n > 1 else None
                        mv_cur = memoryview(last_out_buf)
                        for _ in range(write_n - 1):
                            try:
                                self.ffmpeg_proc.stdin.write(mv_dup)
                            except TypeError:
                                self.ffmpeg_proc.stdin.write(dup_buf.tobytes())
                        try:
                            self.ffmpeg_proc.stdin.write(mv_cur)
                        except TypeError:
                            self.ffmpeg_proc.stdin.write(last_out_buf.tobytes())
                        prev_out_buf = last_out_buf
                    except Exception as e:
                        print(f"[VideoEngine Write Error]: {e}")
                        if self._active_encoder_label != "libx264":
                            self._hw_fallback_triggered = True
                        write_ok = False
                elif self.cv_writer is not None and cv2 is not None:
                    try:
                        if frame is not last_src_frame or last_cv_frame is None:
                            frame_to_write = frame[:self.segment_h, :self.segment_w]
                            out_frame = frame_to_write
                            if (self.output_w, self.output_h) != (self.segment_w, self.segment_h):
                                out_frame = cv2.resize(frame_to_write, (self.output_w, self.output_h), interpolation=cv2.INTER_AREA)
                            last_cv_frame = out_frame
                            last_src_frame = frame
                        dup_fr = prev_cv_frame if prev_cv_frame is not None else last_cv_frame
                        for _ in range(write_n - 1):
                            self.cv_writer.write(dup_fr)
                        self.cv_writer.write(last_cv_frame)
                        prev_cv_frame = last_cv_frame
                    except Exception as e:
                        print(f"[VideoEngine OpenCV Write Error]: {e}")
                        write_ok = False
                else:
                    write_ok = False

                if write_ok:
                    write_fail_streak = 0
                    seg_frames_written += write_n
                    if seg_meta_cur is not None:
                        seg_meta_cur["frames"] = int(seg_frames_written)
                else:
                    write_fail_streak += 1
                    self._close_segment_async(block=False, meta_info=dict(seg_meta_cur) if seg_meta_cur else None)
                    seg_meta_cur = None
                    seg_frames_written = 0
                    last_src_frame = None
                    last_out_buf = None
                    last_cv_frame = None
                    prev_out_buf = None
                    prev_cv_frame = None
                    time.sleep(min(5.0, 0.25 * (2 ** min(write_fail_streak - 1, 4))))
                    continue

                next_tick = seg_perf0 + (seg_frames_written * interval)
                sleep_dur = next_tick - time.perf_counter()
                if sleep_dur > 0:
                    time.sleep(min(0.25, sleep_dur))
        finally:
            self._close_segment_async(block=True, meta_info=dict(seg_meta_cur) if seg_meta_cur else None)


# ------------------------------------------------------------------
#  Контракт незалежного модуля для ModuleRegistry
# ------------------------------------------------------------------
def _create_engine(base_dir, flat_cfg, output_dir, shared_resources=None, on_saved_callback=None, source=None, app_context=None):
    eff_cfg = _merge_runtime_write_cfg(flat_cfg, app_context)
    return VideoEngine(
        base_dir=base_dir,
        config=eff_cfg,
        on_saved_callback=on_saved_callback,
        output_dir=output_dir,
        source=source,
    )


def _update_engine_config(engine, flat_cfg, source=None, shared_resources=None, app_context=None):
    if engine is not None:
        eff_cfg = _merge_runtime_write_cfg(flat_cfg, app_context)
        engine.update_config(eff_cfg, source=source)
        if not engine.allow_disk_write:
            engine.set_allowed(False)
            engine.stop(wait=False)


def _parse_archive_record(fpath: str, base_name: str, root_dir: str, rel_dir: str) -> dict:
    time_parts = base_name.split("_")[0].split("-")
    time_disp = ":".join(time_parts[:3]) if len(time_parts) >= 3 else "--:--:--"
    try:
        mb = os.path.getsize(fpath) / (1024.0 * 1024.0)
    except Exception:
        mb = 0.0
    return {
        "time": time_disp,
        "name": tr("mod.video.archive.record_name", "Video ({mb:.1f} MB)", mb=mb),
    }


_DAY_FOLDER_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SEG_TIME_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})")
_VIDEO_DUR_LOCK = threading.Lock()
_VIDEO_DUR_CACHE = {}  # (fpath, size_bytes, mtime_ns) -> (duration_sec, fps)


def _probe_video_info(fpath: str, size_bytes: int, mtime_ns: int, start_ts: float, mtime_sec: float) -> tuple:
    key = (os.path.normpath(fpath), int(size_bytes), int(mtime_ns))
    with _VIDEO_DUR_LOCK:
        cached = _VIDEO_DUR_CACHE.get(key)
    if cached is not None:
        return cached

    dur = None
    fps_out = 0.0
    if cv2 is not None and size_bytes > 0:
        cap = None
        try:
            if hasattr(cv2, "CAP_PROP_N_THREADS") and hasattr(cv2, "CAP_FFMPEG"):
                try:
                    cap = cv2.VideoCapture(fpath, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
                except Exception:
                    cap = None
            if cap is None or not cap.isOpened():
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                cap = cv2.VideoCapture(fpath)
            if cap is not None and cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                if not math.isnan(fps) and 0.1 < fps <= 240.0:
                    fps_out = fps
                    if not math.isnan(cnt) and cnt > 0.0:
                        dur = cnt / fps
        except Exception:
            dur = None
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    if dur is None or dur <= 0.0 or math.isnan(dur):
        diff = mtime_sec - start_ts
        dur = diff if (0.5 <= diff <= 14400.0) else 300.0

    res = (max(0.5, float(dur)), float(fps_out))
    with _VIDEO_DUR_LOCK:
        if len(_VIDEO_DUR_CACHE) > 2048:
            _VIDEO_DUR_CACHE.clear()
        _VIDEO_DUR_CACHE[key] = res
    return res


def _probe_video_duration_sec(fpath: str, size_bytes: int, mtime_ns: int, start_ts: float, mtime_sec: float) -> float:
    return _probe_video_info(fpath, size_bytes, mtime_ns, start_ts, mtime_sec)[0]


def list_video_segments(cam_archive_dir: str, target_timestamps=None, margin_sec: float = 2.0) -> list:
    """
    Повертає список відеофрагментів камери з точним часом початку/кінця (start_ts, end_ts).
    Використовує <stem>.json sidecar при наявності та віддає пріоритет строгому
    потраплянню [start_ts, end_ts] над дотичними ±margin_sec сусідами.
    """
    video_root = os.path.join(str(cam_archive_dir or ""), "video")
    if not video_root or not os.path.isdir(video_root):
        return []

    ts_list = [float(t) for t in target_timestamps] if target_timestamps is not None else None
    if ts_list is not None and not ts_list:
        return []

    candidates = []
    for root_dir, _, files in os.walk(video_root):
        rel_dir = os.path.relpath(root_dir, video_root)
        rel_parts = [p.lower() for p in rel_dir.split(os.sep) if p and p != "."]
        if "_staging" in rel_parts:
            continue
        day_candidate = rel_dir.split(os.sep)[0] if rel_dir != "." else ""
        for fname in files:
            if not fname.lower().endswith((".mp4", ".avi", ".mkv")):
                continue
            fpath = os.path.join(root_dir, fname)
            try:
                st = os.stat(fpath)
            except Exception:
                continue
            if st.st_size < 256:
                continue

            mtime_sec = float(st.st_mtime)
            day_str = day_candidate if _DAY_FOLDER_RE.match(day_candidate) else datetime.fromtimestamp(mtime_sec).strftime("%Y-%m-%d")
            stem = os.path.splitext(fname)[0]
            m_t = _SEG_TIME_RE.match(stem)
            if m_t:
                hh, mm, ss = m_t.group(1), m_t.group(2), m_t.group(3)
                time_str = f"{hh}:{mm}:{ss}"
                try:
                    start_ts = float(datetime.strptime(f"{day_str} {hh}:{mm}:{ss}", "%Y-%m-%d %H:%M:%S").timestamp())
                except Exception:
                    start_ts = mtime_sec
            else:
                dt_m = datetime.fromtimestamp(mtime_sec)
                day_str = dt_m.strftime("%Y-%m-%d")
                time_str = dt_m.strftime("%H:%M:%S")
                start_ts = mtime_sec

            if ts_list is not None:
                coarse_end = mtime_sec if mtime_sec > (start_ts + 1.0) else (start_ts + 1800.0)
                if not any((start_ts - margin_sec - 3.0) <= t <= (coarse_end + margin_sec + 5.0) for t in ts_list):
                    continue

            meta = _read_video_meta(fpath)
            meta_start = meta.get("start_ts")
            if isinstance(meta_start, (int, float)) and not math.isnan(float(meta_start)) and float(meta_start) > 0:
                start_ts = float(meta_start)

            meta_dur = meta.get("duration_sec")
            meta_fps = meta.get("fps")
            if (
                meta.get("finalized") is True
                and isinstance(meta_dur, (int, float))
                and not math.isnan(float(meta_dur))
                and float(meta_dur) > 0.1
                and isinstance(meta_fps, (int, float))
                and not math.isnan(float(meta_fps))
                and float(meta_fps) > 0.1
            ):
                dur_sec = float(meta_dur)
                fps_val = float(meta_fps)
            else:
                dur_sec, fps_val = _probe_video_info(fpath, st.st_size, st.st_mtime_ns, start_ts, mtime_sec)
                if fps_val <= 0.1 and isinstance(meta_fps, (int, float)) and not math.isnan(float(meta_fps)) and float(meta_fps) > 0.1:
                    fps_val = float(meta_fps)
            end_ts = start_ts + dur_sec

            if ts_list is not None:
                if not any((start_ts - margin_sec) <= t <= (end_ts + margin_sec) for t in ts_list):
                    continue

            candidates.append({
                "path": fpath,
                "filename": fname,
                "day": day_str,
                "time": time_str,
                "start_ts": float(start_ts),
                "end_ts": float(end_ts),
                "duration_sec": float(dur_sec),
                "fps": float(fps_val),
                "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                "hit_timestamps": [],
            })

    if ts_list is None:
        out = candidates
    else:
        for t in sorted(ts_list):
            strict_segs = [s for s in candidates if s["start_ts"] <= t <= s["end_ts"]]
            if strict_segs:
                for s in strict_segs:
                    s["hit_timestamps"].append(t)
            else:
                near_segs = [s for s in candidates if (s["start_ts"] - margin_sec) <= t <= (s["end_ts"] + margin_sec)]
                if near_segs:
                    best_s = min(
                        near_segs,
                        key=lambda s: (
                            min(abs(t - s["start_ts"]), abs(t - s["end_ts"])),
                            abs(t - (s["start_ts"] + s["end_ts"]) * 0.5),
                        ),
                    )
                    best_s["hit_timestamps"].append(t)
        out = [s for s in candidates if s["hit_timestamps"]]

    out.sort(key=lambda s: (s["start_ts"], s["filename"]))
    return out


MODULE_SPEC = {
    "id": "video",
    "version": "2.0.0",
    "order": 40,
    "kind": "recorder",
    "writes_to_disk": True,
    "name": "Video Recording",
    "icon": "🎬",
    "short_badge": "",
    "description": "Continuous cyclic background video recording of the main stream (main_source) without overlays.",
    "on_help": "Enable continuous cyclic background video recording of this camera's main stream (main_source) without overlays.",
    "provides": ["video_recorder"],
    "library_deps": ["imageio-ffmpeg", "opencv-python"],
    "settings_schema": [
        {
            "key": "codec",
            "type": "choice",
            "default": "libx264",
            "label": "Encoder / Codec:",
            "choices_provider": get_codec_choices,
            "help": (
                "Video Recording Processor & Codec\n"
                "• copy — DIRECT RTSP/HTTP STREAM RECORDING without re-encoding! Almost 0% CPU and GPU load. "
                "Ignores CRF/FPS/Preset/Scale and splits on camera keyframes (not suitable for USB webcams like 0).\n"
                "• h264_nvenc / hevc_nvenc / av1_nvenc — NVIDIA GPU hardware encoding (minimal CPU).\n"
                "• h264_qsv / hevc_qsv — Intel QuickSync hardware encoding.\n"
                "• h264_amf / hevc_amf — AMD Radeon hardware encoding.\n"
                "• libx264 / libx265 — software CPU compression.\n"
                "• mp4v — fallback OpenCV codec."
            ),
        },
        {
            "key": "duration_min",
            "type": "float",
            "default": 5.0,
            "min": 0.05,
            "max": 180.0,
            "step": 1.0,
            "label": "Segment Duration (min):",
            "help": "Maximum duration of a single video segment file in minutes (default 5 min; 1 or 10 supported).",
        },
        {
            "key": "record_only_with_objects",
            "type": "bool",
            "default": False,
            "label": "Record only while AI object is in frame (up to segment duration)",
            "help": (
                "Record a video fragment only while at least one active AI module detects an object in the frame, "
                "stopping automatically after the object leaves (3s hold) and never exceeding the configured Segment Duration.\n\n"
                "Objects currently detected by AI:\n"
                "• People & Vehicles module (YOLO11n): Person; and when vehicle detection is enabled: "
                "Bicycle, Car, Motorcycle, Airplane, Bus, Train, Truck, Boat.\n"
                "• License Plates module: vehicle license plates.\n"
                "• Faces module: human faces (known and unknown)."
            ),
        },
        {
            "key": "preset",
            "type": "choice",
            "default": "veryfast",
            "label": "Compression Speed Preset:",
            "choices": [(p, p) for p in ALLOWED_X264_PRESETS],
            "disable_when": {"codec": "copy"},
            "help": "Compression speed/efficiency (veryfast is optimal; ultrafast yields 4–5× larger files). Inactive in 'copy' mode.",
        },
        {
            "key": "crf",
            "type": "int",
            "default": 30,
            "min": 0,
            "max": 51,
            "step": 1,
            "label": "Quality CRF / CQ (0–51):",
            "disable_when": {"codec": "copy"},
            "help": "Video quality (0–51; lower = sharper and larger file). 28–31 is optimal for CCTV. Inactive in 'copy' mode.",
        },
        {
            "key": "fps",
            "type": "float",
            "default": 15.0,
            "min": 1.0,
            "max": 60.0,
            "step": 1.0,
            "label": "Frame Rate (FPS):",
            "disable_when": {"codec": "copy"},
            "help": "Target frame rate of archived MP4 (1–60; 12–15 fps saves disk and CPU). Inactive in 'copy' mode.",
        },
        {
            "key": "keyframe_sec",
            "type": "float",
            "default": 6.0,
            "min": 0.5,
            "max": 60.0,
            "step": 0.5,
            "label": "Keyframe Interval (sec):",
            "disable_when": {"codec": "copy"},
            "help": "Interval between keyframes in seconds (5–8 s optimal). More frequent keyframes allow faster seeking (+25% size). Inactive in 'copy'.",
        },
        {
            "key": "max_bitrate_kbps",
            "type": "int",
            "default": 900,
            "min": 0,
            "max": 50000,
            "step": 100,
            "label": "Max Bitrate (kbps, 0=unlimited):",
            "disable_when": {"codec": "copy"},
            "help": "Bitrate cap (kbps, 0 = unlimited). Prevents night sensor noise from inflating file size. Inactive in 'copy'.",
        },
        {
            "key": "max_height",
            "type": "int",
            "default": 0,
            "min": 0,
            "max": 4320,
            "step": 120,
            "label": "Max Height (px, 0=original):",
            "disable_when": {"codec": "copy"},
            "help": "Maximum height of archived MP4 (px; 0 = original camera height; 720 or 480 lowers size and CPU without affecting AI). Inactive in 'copy'.",
        },
        {
            "key": "delete_older_days",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 3650.0,
            "step": 1.0,
            "disk_write": True,
            "label": "Auto-delete older than (days):",
            "help": "Automatically delete video clips from this camera older than N days (0 = keep forever).",
        },
        {
            "key": "date_from",
            "key_to": "date_to",
            "type": "date_range",
            "default": "",
            "default_to": "",
            "label": "Active Schedule (Dates):",
            "help": "Start and end dates for video recording (YYYY-MM-DD, empty = unlimited).",
        },
    ],
    "notices": [
        {
            "after_key": "codec",
            "when": {"codec": "copy"},
            "text": (
                "⚡ DIRECT STREAM COPY ACTIVE (copy): FFmpeg saves the incoming RTSP/HTTP stream without decoding or re-encoding (~0% CPU/GPU). "
                "Preset, CRF, FPS, Keyframe, Max Bitrate, and Max Height do not apply. Do not use 'copy' for webcams (0)."
            ),
            "fg": "#00e5ff",
            "bg": "#1b2c3b",
        }
    ],
    "archive": {
        "has_archive": True,
        "button_label": "🎬 Video",
        "sidebar_title": "Video Recording Archive",
        "icon": "🎬",
        "record_type": "video",
        "extensions": (".mp4", ".avi", ".mkv"),
        "parse_record": _parse_archive_record,
        "list_segments": list_video_segments,
    },
    "is_ready": is_ready,
    "refresh_capabilities": refresh_capabilities,
    "get_status_summary": get_status_summary,
    "ensure_resources": ensure_resources,
    "recommend_settings": recommend_settings,
    "create_shared_resources": None,
    "create_engine": _create_engine,
    "update_engine_config": _update_engine_config,
    "start_engine": lambda eng: eng.start() if eng is not None else None,
    "stop_engine": lambda eng, wait=True: eng.stop(wait=wait) if eng is not None else None,
    "restart_if_mode_changed": lambda eng: eng.restart_if_mode_changed() if eng is not None else None,
    "set_allowed": lambda eng, allowed: eng.set_allowed(allowed) if eng is not None else None,
    "set_ai_object_present": lambda eng, present: eng.set_ai_object_present(present) if eng is not None else None,
    "push_frame": lambda eng, frame, allowed=True, frame_ts=None, ai_object_present=None: eng.push_frame(frame, allowed=allowed, frame_ts=frame_ts, ai_object_present=ai_object_present) if eng is not None else None,
    "needs_decoded_frames": lambda eng, cfg, src: not (eng is not None and eng.is_direct_copy_active()),
    "is_recording": lambda eng: bool(eng is not None and eng.is_currently_recording()),
    "get_active_encoder_label": lambda eng: eng.get_active_encoder_label() if eng is not None else "",
    "is_file_busy": lambda eng, fpath: bool(eng is not None and eng.is_file_busy(fpath)),
}
