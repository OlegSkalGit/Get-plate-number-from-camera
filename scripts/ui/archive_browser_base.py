import os
import sys
import time
import queue
import subprocess
import threading
from collections import OrderedDict
from datetime import datetime
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

from scripts.core.i18n import tr
from scripts.ui.helpers import (
    format_pos_str,
    update_photo_image,
    update_scale_range_and_value,
    select_best_video_segment_for_event,
    open_video_capture_for_playback,
    seek_video_capture,
)

try:
    import cv2
except ImportError:
    cv2 = None

_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)


def render_contained_pil(pim: Image.Image, box_w: int, box_h: int, bg_rgb=(16, 17, 24)) -> Image.Image:
    bw = max(8, int(box_w))
    bh = max(8, int(box_h))
    src = pim.convert("RGB")
    ow, oh = src.size
    if ow <= 0 or oh <= 0:
        return Image.new("RGB", (bw, bh), bg_rgb)
    scale = min(bw / float(ow), bh / float(oh))
    nw = max(1, int(round(ow * scale)))
    nh = max(1, int(round(oh * scale)))
    resized = src.resize((nw, nh), _LANCZOS)
    canvas = Image.new("RGB", (bw, bh), bg_rgb)
    canvas.paste(resized, ((bw - nw) // 2, (bh - nh) // 2))
    return canvas


def ask_text_modal(parent, title: str, prompt: str, initial_val: str = ""):
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.configure(bg="#181922")
    dlg.resizable(False, False)
    dlg.transient(parent)
    dlg.grab_set()

    res = {"value": None}
    body = tk.Frame(dlg, bg="#181922", padx=18, pady=16)
    body.pack(fill=tk.BOTH, expand=True)

    tk.Label(
        body, text=prompt, fg="#e0e4f0", bg="#181922",
        font=("Segoe UI", 9), justify=tk.LEFT, wraplength=380
    ).pack(anchor=tk.W, pady=(0, 8))

    var = tk.StringVar(value=initial_val)
    entry = tk.Entry(
        body, textvariable=var, width=40,
        bg="#262836", fg="#ffffff", insertbackground="white",
        relief=tk.FLAT, font=("Segoe UI", 10)
    )
    entry.pack(fill=tk.X, ipady=5, pady=(0, 14))
    entry.select_range(0, tk.END)
    entry.focus_set()

    btns = tk.Frame(body, bg="#181922")
    btns.pack(fill=tk.X)

    def _ok(*_):
        val = var.get().strip()
        if not val:
            return
        res["value"] = val
        dlg.destroy()

    def _cancel(*_):
        dlg.destroy()

    tk.Button(
        btns, text=tr("ui.common.cancel", "Cancel"), command=_cancel,
        bg="#323544", fg="#d5dae8", relief=tk.FLAT,
        font=("Segoe UI", 9, "bold"), padx=14, pady=5, cursor="hand2"
    ).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(
        btns, text=tr("ui.common.save", "Save"), command=_ok,
        bg="#007acc", fg="#ffffff", relief=tk.FLAT,
        font=("Segoe UI", 9, "bold"), padx=16, pady=5, cursor="hand2"
    ).pack(side=tk.RIGHT)

    dlg.bind("<Return>", _ok)
    dlg.bind("<Escape>", _cancel)
    dlg.update_idletasks()
    try:
        px = parent.winfo_rootx() + (parent.winfo_width() - dlg.winfo_width()) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - dlg.winfo_height()) // 2
        dlg.geometry(format_pos_str(px, py))
    except Exception:
        pass
    dlg.wait_window()
    return res["value"]


class ThumbLRUCache:
    """Обмежений LRU-кеш мініатюр (OrderedDict із move_to_end при доступі)."""

    def __init__(self, max_items: int = 600):
        self._max_items = max(16, int(max_items))
        self._store = OrderedDict()

    def get(self, key):
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def set(self, key, value):
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._max_items:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()

    def __len__(self):
        return len(self._store)


class ArchiveBrowserMixin:
    """
    Спільна база для архівних вікон (PeopleWindow та PlatesWindow):
    - черга UI-викликів із фонових потоків + фонові мутації БД без зависань UI;
    - LRU-кеш мініатюр, пошук відеосегментів за таймстемпами;
    - побудова дерева таймлайну зі збереженням відкритих днів і скролу;
    - вбудований OpenCV-відеоплеєр із PhotoImage.paste() і debounce повзунка;
    - контроль блокування фонових оновлень під час модальних вікон і взаємодії.
    """

    _BROWSER_I18N_NS = "people"  # перевизначається в підкласах ("people" або "plates")
    _DEFAULT_CARDS_PAGE_SIZE = 120

    def _init_browser_base(self):
        self._is_closing = False
        self._active_modal_count = 0
        self._load_in_flight = False
        self._pending_live_refresh = False
        self._pending_flush_after_id = None
        self._vid_slider_dragging = False
        self._tl_tree_syncing = False
        self._load_seq = 0
        self._video_seq = 0
        self._notify_after_id = None
        self._init_refresh_after_id = None
        self._search_debounce_id = None
        self._ui_queue = queue.SimpleQueue()
        self._ui_poll_after_id = None
        self._thumb_cache = ThumbLRUCache(max_items=600)
        self._cards_page_limit = self._DEFAULT_CARDS_PAGE_SIZE
        self._load_more_btn = None

        # Стан відеоплеєра
        self._vid_cap = None
        self._vid_path = None
        self._vid_fps = 15.0
        self._vid_total_frames = 0
        self._vid_curr_frame = 0
        self._vid_playing = False
        self._vid_speed = 1
        self._vid_after_id = None
        self._vid_slider_seek_after_id = None
        self._vid_slider_pending_idx = None
        self._vid_updating_slider = False
        self._vid_photo_tk = None
        self._vid_canvas_img_id = None
        self._vid_last_frame_bgr = None
        self._vid_last_render_size = None

    def _drain_ui_queue(self):
        if self._is_closing:
            return
        processed = 0
        while processed < 32:
            try:
                cb, args = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            processed += 1
            if self._is_closing:
                return
            try:
                cb(*args)
            except Exception as e:
                print(f"[{self.__class__.__name__} ui_queue error]: {e}")
        if not self._is_closing:
            try:
                if self.win.winfo_exists():
                    self._ui_poll_after_id = self.win.after(20, self._drain_ui_queue)
            except Exception:
                pass

    def _schedule_search_debounce(self, callback, delay_ms: int = 180):
        if self._is_closing:
            return
        if self._search_debounce_id is not None:
            try:
                self.win.after_cancel(self._search_debounce_id)
            except Exception:
                pass
            self._search_debounce_id = None
        try:
            if self.win.winfo_exists():
                self._search_debounce_id = self.win.after(int(delay_ms), lambda: self._run_debounced_search(callback))
        except Exception:
            pass

    def _run_debounced_search(self, callback):
        self._search_debounce_id = None
        if not self._is_closing:
            self._cards_page_limit = self._DEFAULT_CARDS_PAGE_SIZE
            callback()

    def _run_bg_mutation(self, work_fn, done_cb):
        """Виконує важку операцію запису/видалення в фоновому потоці, не блокуючи UI."""
        self._enter_modal()

        def _worker():
            res = None
            err = None
            try:
                res = work_fn()
            except Exception as e:
                err = e

            def _finish():
                try:
                    if not self._is_closing and self.win.winfo_exists():
                        done_cb(res, err)
                finally:
                    self._exit_modal(schedule_flush=True)

            try:
                self._ui_queue.put((_finish, ()))
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _is_operator_mode(self) -> bool:
        try:
            return bool(self.cfg_mgr and self.cfg_mgr.is_operator_mode())
        except Exception:
            return False

    def _get_cameras_info(self) -> list:
        cams = self.cfg_mgr.get_cameras() or []
        out = []
        for c in cams:
            uid = str(c.get("uuid") or "")
            if not uid:
                continue
            out.append({
                "uuid": uid,
                "name": str(c.get("name") or uid),
                "archive_dir": self.cfg_mgr.get_camera_archive_dir(uid),
            })
        return out

    @staticmethod
    def _file_sig(path: str):
        if not path:
            return None
        try:
            st = os.stat(path)
            return (os.path.normpath(path), int(st.st_mtime_ns), int(st.st_size))
        except Exception:
            return None

    def _get_cached_thumb(self, path: str, size_wh: tuple, *, contained: bool = False):
        sig = self._file_sig(path)
        if sig is None:
            return None, None
        key = (sig[0], sig[1], sig[2], int(size_wh[0]), int(size_wh[1]), bool(contained))
        cached = self._thumb_cache.get(key)
        if cached is not None:
            return cached, sig
        try:
            with Image.open(path) as pim:
                pim.load()
                if contained:
                    out_im = render_contained_pil(pim, int(size_wh[0]), int(size_wh[1]))
                else:
                    out_im = pim.resize((int(size_wh[0]), int(size_wh[1])), _LANCZOS)
                tkimg = ImageTk.PhotoImage(out_im)
            self._thumb_cache.set(key, tkimg)
            return tkimg, sig
        except Exception:
            return None, None

    @staticmethod
    def _compute_videos_sig(vids: list):
        return tuple(
            (
                str(v.get("path") or ""),
                bool(v.get("busy")),
                float(v.get("latest_hit_ts") or 0.0),
                tuple((float(h.get("event_ts") or 0.0), float(h.get("seek_sec") or 0.0)) for h in (v.get("hits") or [])),
            )
            for v in (vids or [])
        )

    def _find_matching_videos_for_events(self, events: list) -> list:
        if not events:
            return []
        try:
            video_mods = self.registry.list_by_capability("video_recorder")
        except Exception:
            video_mods = []

        list_fn = None
        for ent in video_mods:
            arch = (ent.get("spec") or {}).get("archive") or {}
            fn = arch.get("list_segments")
            if callable(fn):
                list_fn = fn
                break
        if not callable(list_fn):
            return []

        ts_by_cam = {}
        for ev in events:
            cuid = str(ev.get("camera_uuid") or "")
            ts_by_cam.setdefault(cuid, []).append(float(ev["timestamp"]))

        cams_by_uid = {c["uuid"]: c for c in self._get_cameras_info()}
        matched = []
        for cuid, ts_list in ts_by_cam.items():
            cam_info = cams_by_uid.get(cuid)
            if not cam_info:
                continue
            cam_arch = cam_info["archive_dir"]
            unit = self.camera_manager.get_unit(cuid)
            try:
                segs = list_fn(cam_arch, target_timestamps=ts_list, margin_sec=2.5)
            except Exception:
                segs = []

            for seg in (segs or []):
                fpath = seg["path"]
                is_busy = bool(unit and unit.is_archive_file_busy("video", fpath))
                seg_fps = float(seg.get("fps") or 0.0)
                end_pad = min(0.25, 0.5 / seg_fps) if seg_fps > 0.1 else 0.05
                hits = []
                for h_ts in (seg.get("hit_timestamps") or []):
                    rel_sec = max(0.0, float(h_ts) - float(seg["start_ts"]))
                    if seg.get("duration_sec"):
                        rel_sec = min(rel_sec, max(0.0, float(seg["duration_sec"]) - end_pad))
                    hits.append({
                        "event_ts": float(h_ts),
                        "seek_sec": rel_sec,
                        "time_str": datetime.fromtimestamp(float(h_ts)).strftime("%H:%M:%S"),
                    })
                if not hits:
                    continue
                matched.append({
                    "kind": "video",
                    "camera_uuid": cuid,
                    "camera_name": cam_info["name"],
                    "path": fpath,
                    "filename": seg["filename"],
                    "day": seg["day"],
                    "time": seg["time"],
                    "start_ts": float(seg["start_ts"]),
                    "end_ts": float(seg["end_ts"]),
                    "duration_sec": float(seg["duration_sec"]),
                    "fps": seg_fps,
                    "size_mb": float(seg["size_mb"]),
                    "busy": is_busy,
                    "hits": hits,
                    "timestamp": hits[0]["event_ts"],
                    "latest_hit_ts": hits[-1]["event_ts"],
                    "seek_sec": hits[0]["seek_sec"],
                })

        matched.sort(key=lambda v: (v["timestamp"], v["filename"]))
        return matched

    def _find_matching_video_for_event(self, ev: dict):
        return select_best_video_segment_for_event(self._matched_videos, ev, margin_sec=2.5)

    # ------------------------------------------------------------------
    # Блокування та планування живого фонового оновлення
    # ------------------------------------------------------------------
    def _is_live_refresh_blocked(self) -> bool:
        if (
            self._is_closing
            or getattr(self, "_reanalyzing_all", False)
            or self._active_modal_count > 0
            or self._vid_slider_dragging
        ):
            return True
        try:
            if self.win.winfo_exists():
                grab_w = self.win.grab_current()
                if grab_w is not None and grab_w.winfo_toplevel() is not self.win:
                    return True
        except Exception:
            pass
        return False

    def _enter_modal(self):
        self._active_modal_count += 1

    def _exit_modal(self, schedule_flush: bool = True):
        self._active_modal_count = max(0, self._active_modal_count - 1)
        if schedule_flush and self._pending_live_refresh and not self._is_closing:
            self._schedule_pending_live_refresh(delay_ms=80)

    def _schedule_pending_live_refresh(self, delay_ms: int = 120):
        if self._is_closing:
            return
        if self._pending_flush_after_id is not None:
            try:
                self.win.after_cancel(self._pending_flush_after_id)
            except Exception:
                pass
            self._pending_flush_after_id = None
        try:
            if self.win.winfo_exists():
                self._pending_flush_after_id = self.win.after(int(delay_ms), self._flush_pending_live_refresh)
        except Exception:
            pass

    def _flush_pending_live_refresh(self):
        self._pending_flush_after_id = None
        if self._is_closing or not self._pending_live_refresh:
            return
        if self._is_live_refresh_blocked() or self._load_in_flight:
            return
        self._pending_live_refresh = False
        self._trigger_live_refresh()

    # ------------------------------------------------------------------
    # Спільна побудова дерева таймлайну зі збереженням скролу та вузлів
    # ------------------------------------------------------------------
    def _apply_timeline_tree(
        self,
        raw_items: list,
        grouped: dict,
        ordered_days: list,
        new_tl_sig,
        *,
        reload_media: bool = True,
        preserve_scroll: bool = True,
        empty_key: str,
        empty_default: str,
    ):
        prev_selected_key = self._current_item.get("item_key") if self._current_item else None

        if not reload_media and self._rendered_tl_sig == new_tl_sig and self.tl_tree.get_children():
            self._timeline_items = raw_items
            by_key = {it["item_key"]: it for it in raw_items}
            for iid, old_it in list(self._tree_item_map.items()):
                fresh = by_key.get(old_it["item_key"])
                if fresh is not None:
                    self._tree_item_map[iid] = fresh
            if prev_selected_key and prev_selected_key in by_key:
                self._current_item = by_key[prev_selected_key]
                self.lbl_item_header.configure(text=self._format_item_header(self._current_item))
                if self._current_item.get("kind") == "video":
                    self._refresh_video_hits_bar_if_needed(self._current_item["video"])
                self._update_item_action_buttons()
            return

        prev_day_nodes = self.tl_tree.get_children()
        had_days = bool(prev_day_nodes)
        open_days = set()
        known_days = set()
        for d_id in prev_day_nodes:
            d_txt = self.tl_tree.item(d_id, "text")
            if d_txt.startswith("📁 "):
                d_name = d_txt[2:].strip()
                known_days.add(d_name)
                if self.tl_tree.item(d_id, "open"):
                    open_days.add(d_name)

        prev_yview_top = 0.0
        top_anchor = None
        if preserve_scroll and had_days:
            try:
                prev_yview_top = float(self.tl_tree.yview()[0])
                if prev_yview_top > 0.001:
                    top_iid = self.tl_tree.identify_row(4)
                    if top_iid:
                        if top_iid in self._tree_item_map:
                            top_anchor = ("item", self._tree_item_map[top_iid]["item_key"])
                        else:
                            t_txt = self.tl_tree.item(top_iid, "text")
                            if t_txt.startswith("📁 "):
                                top_anchor = ("day", t_txt[2:].strip())
            except Exception:
                pass

        self._tl_tree_syncing = True
        try:
            if prev_day_nodes:
                self.tl_tree.delete(*prev_day_nodes)
            self._tree_item_map.clear()
            self._timeline_items = raw_items
            self._rendered_tl_sig = new_tl_sig

            reselect_iid = None
            reselect_day_iid = None
            first_iid = None

            for day_str in ordered_days:
                is_open = (day_str in open_days) if (had_days and day_str in known_days) else True
                day_node = self.tl_tree.insert("", "end", text=f"📁 {day_str}", open=is_open)
                for item in grouped[day_str]:
                    iid = self.tl_tree.insert(day_node, "end", text=item["_row_text"])
                    self._tree_item_map[iid] = item
                    if first_iid is None:
                        first_iid = iid
                    if prev_selected_key and item["item_key"] == prev_selected_key:
                        reselect_iid = iid
                        reselect_day_iid = day_node

            target_iid = reselect_iid or first_iid
            if target_iid is not None:
                if reselect_day_iid is not None:
                    self.tl_tree.item(reselect_day_iid, open=True)
                self.tl_tree.selection_set(target_iid)
                self.tl_tree.focus(target_iid)
                target_item = self._tree_item_map[target_iid]
                same_item_kept = bool(prev_selected_key and reselect_iid is not None)
                if reload_media or not same_item_kept:
                    self._show_timeline_item(target_item)
                else:
                    self._current_item = target_item
                    self.lbl_item_header.configure(text=self._format_item_header(target_item))
                    if target_item.get("kind") == "video":
                        vid = target_item["video"]
                        if self._vid_cap is None and not vid.get("busy"):
                            self._show_timeline_item(target_item)
                        else:
                            self._refresh_video_hits_bar_if_needed(vid)
                            self._update_item_action_buttons()
                    else:
                        self._update_item_action_buttons()

                if preserve_scroll and had_days:
                    if prev_yview_top > 0.001:
                        visible_rows = 0
                        anchor_idx = None
                        for d_node in self.tl_tree.get_children():
                            d_row = visible_rows
                            visible_rows += 1
                            dt = self.tl_tree.item(d_node, "text")
                            dn = dt[2:].strip() if dt.startswith("📁 ") else ""
                            if top_anchor == ("day", dn):
                                anchor_idx = d_row
                            if self.tl_tree.item(d_node, "open"):
                                for ch_id in self.tl_tree.get_children(d_node):
                                    c_row = visible_rows
                                    visible_rows += 1
                                    ch_it = self._tree_item_map.get(ch_id)
                                    if ch_it and top_anchor == ("item", ch_it["item_key"]):
                                        anchor_idx = c_row
                        self.tl_tree.update_idletasks()
                        if anchor_idx is not None and visible_rows > 0:
                            self.tl_tree.yview_moveto(max(0.0, min(1.0, anchor_idx / float(visible_rows))))
                        else:
                            self.tl_tree.yview_moveto(prev_yview_top)
                elif not preserve_scroll:
                    self.tl_tree.see(target_iid)
            else:
                self._clear_media_stage_by_key(empty_key, empty_default)

            self.tl_tree.update_idletasks()
        finally:
            self._tl_tree_syncing = False

    def _on_timeline_select(self, event=None):
        if self._tl_tree_syncing:
            return
        sel = self.tl_tree.selection()
        if not sel:
            return
        item = self._tree_item_map.get(sel[0])
        if item is None:
            return
        if event is not None and self._current_item is not None and item.get("item_key") == self._current_item.get("item_key"):
            return
        self._show_timeline_item(item)

    def _clear_media_stage_by_key(self, key: str, default_text: str):
        self._stop_video_player()
        self._current_item = None
        self._last_active_img_sig = None
        self._rendered_hits_sig = None
        self._media_empty_key = (key, default_text)
        self.lbl_item_header.configure(text=tr(key, default_text))
        self.video_panel.pack_forget()
        self.img_panel.pack_forget()
        self._crop_preview_tk = None
        self._screen_preview_tk = None
        self._update_item_action_buttons()

    # ------------------------------------------------------------------
    # Вбудований відеоплеєр (PhotoImage.paste + debounce скрабінгу)
    # ------------------------------------------------------------------
    @staticmethod
    def _format_sec(sec: float) -> str:
        s = max(0, int(round(sec)))
        if s >= 3600:
            h, rem = divmod(s, 3600)
            m, s2 = divmod(rem, 60)
            return f"{h:d}:{m:02d}:{s2:02d}"
        m, s2 = divmod(s, 60)
        return f"{m:02d}:{s2:02d}"

    def _stop_video_player(self):
        self._vid_playing = False
        self._rendered_hits_sig = None
        for attr in ("_vid_after_id", "_vid_slider_seek_after_id"):
            aid = getattr(self, attr, None)
            if aid is not None:
                try:
                    self.win.after_cancel(aid)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._vid_slider_pending_idx = None
        if self._vid_cap is not None:
            try:
                self._vid_cap.release()
            except Exception:
                pass
            self._vid_cap = None
        self._vid_path = None
        self._vid_total_frames = 0
        self._vid_curr_frame = 0
        self._vid_photo_tk = None
        self._vid_canvas_img_id = None
        self._vid_last_frame_bgr = None
        self._vid_last_render_size = None
        try:
            self.btn_vid_play.configure(text="▶", bg="#28a745")
            self.lbl_vid_time.configure(text="00:00/00:00")
            self._vid_updating_slider = True
            update_scale_range_and_value(self.vid_slider, self.vid_slider_var, 0, 1)
        except Exception:
            pass
        finally:
            self._vid_updating_slider = False

    def _set_video_placeholder(self, text: str, color: str = "#9ba3b8"):
        self.vid_canvas.delete("all")
        self._vid_canvas_img_id = None
        self._vid_photo_tk = None
        cw = max(120, self.vid_canvas.winfo_width())
        ch = max(120, self.vid_canvas.winfo_height())
        self.vid_canvas.create_text(
            cw // 2, ch // 2, text=text, fill=color, font=("Segoe UI", 10, "bold"), justify=tk.CENTER, tags="ph"
        )

    def _refresh_video_canvas_center(self):
        cw = max(64, self.vid_canvas.winfo_width())
        ch = max(64, self.vid_canvas.winfo_height())
        if self.vid_canvas.find_withtag("ph"):
            self.vid_canvas.coords("ph", cw // 2, ch // 2)
        if self._vid_last_frame_bgr is not None:
            prev_sz = self._vid_last_render_size
            if prev_sz is None or abs(cw - prev_sz[0]) > 2 or abs(ch - prev_sz[1]) > 2:
                self._render_video_frame(self._vid_last_frame_bgr)
                return
        if self._vid_canvas_img_id is not None and self.vid_canvas.find_withtag("vframe"):
            self.vid_canvas.coords(self._vid_canvas_img_id, cw // 2, ch // 2)

    def _render_video_frame(self, bgr_img):
        if bgr_img is None or getattr(bgr_img, "size", 0) == 0:
            return
        try:
            cw = max(64, self.vid_canvas.winfo_width())
            ch = max(64, self.vid_canvas.winfo_height())
            oh, ow = bgr_img.shape[:2]
            if ow <= 0 or oh <= 0:
                return
            scale = min(cw / float(ow), ch / float(oh))
            dw = max(1, int(round(ow * scale)))
            dh = max(1, int(round(oh * scale)))
            if cv2 is not None:
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                resized = cv2.resize(bgr_img, (dw, dh), interpolation=interp)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
            else:
                rgb = bgr_img[:, :, ::-1]
                pil_img = Image.fromarray(rgb).resize((dw, dh), _BILINEAR)
            self._vid_last_frame_bgr = bgr_img
            prev_sz = self._vid_last_render_size
            self._vid_last_render_size = (cw, ch)
            prev_tk = self._vid_photo_tk
            self._vid_photo_tk = update_photo_image(prev_tk, pil_img)

            self.vid_canvas.delete("ph")
            if self._vid_canvas_img_id is None or not self.vid_canvas.find_withtag("vframe"):
                self.vid_canvas.delete("vframe")
                self._vid_canvas_img_id = self.vid_canvas.create_image(
                    cw // 2, ch // 2, anchor=tk.CENTER, image=self._vid_photo_tk, tags="vframe"
                )
            else:
                if prev_sz != (cw, ch):
                    self.vid_canvas.coords(self._vid_canvas_img_id, cw // 2, ch // 2)
                if self._vid_photo_tk is not prev_tk:
                    self.vid_canvas.itemconfigure(self._vid_canvas_img_id, image=self._vid_photo_tk)
        except Exception:
            pass

    def _update_vid_time_ui(self):
        tot = max(1, self._vid_total_frames)
        cur = max(0, min(tot - 1, self._vid_curr_frame))
        fps = max(1.0, self._vid_fps)
        self.lbl_vid_time.configure(text=f"{self._format_sec(cur / fps)}/{self._format_sec(tot / fps)}")
        self._vid_updating_slider = True
        try:
            update_scale_range_and_value(self.vid_slider, self.vid_slider_var, cur, max(1, tot - 1))
        finally:
            self._vid_updating_slider = False

    def _refresh_video_hits_bar_if_needed(self, vid: dict):
        ns = self._BROWSER_I18N_NS
        hits = list((vid or {}).get("hits") or [])
        hits_sig = tuple(
            (float(h.get("event_ts") or 0.0), float(h.get("seek_sec") or 0.0), str(h.get("time_str") or ""))
            for h in hits
        )
        if (
            self._rendered_hits_sig == hits_sig
            and self._vid_hits_lbl is not None
            and self._vid_hits_lbl.winfo_exists()
        ):
            return
        self._rendered_hits_sig = hits_sig
        for ch in list(self.vid_hits_bar.winfo_children()):
            ch.destroy()

        self._vid_hits_lbl = tk.Label(
            self.vid_hits_bar,
            text=tr(f"ui.{ns}.vid_hits_label", "Appearances in video:"),
            fg="#9ba3b8",
            bg="#181a24",
            font=("Segoe UI", 8),
        )
        self._vid_hits_lbl.pack(side=tk.LEFT, padx=(0, 6))
        for hit in hits:
            s_sec = float(hit["seek_sec"])
            tk.Button(
                self.vid_hits_bar,
                text=f"▶ {hit['time_str']} (+{self._format_sec(s_sec)})",
                command=lambda sec=s_sec: self._seek_video_sec(sec),
                bg="#283548",
                fg="#00e5ff",
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=2,
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=2)

    def _load_video_item(self, vid: dict, override_seek_sec: float = None):
        ns = self._BROWSER_I18N_NS
        self._stop_video_player()
        self._vid_ph_spec = None
        self._refresh_video_hits_bar_if_needed(vid)

        fpath = str(vid.get("path") or "")
        if not fpath or not os.path.exists(fpath):
            self._vid_ph_spec = (f"ui.{ns}.vid_ph.missing", "[Video file missing]", "#ff6666")
            self._set_video_placeholder(tr(*self._vid_ph_spec[:2]), color="#ff6666")
            return
        if vid.get("busy"):
            self._vid_ph_spec = (f"ui.{ns}.vid_ph.recording", "[Video file is still recording...]", "#ffcc00")
            self._set_video_placeholder(tr(*self._vid_ph_spec[:2]), color="#ffcc00")
            return
        if cv2 is None:
            self._vid_ph_spec = (
                f"ui.{ns}.vid_ph.no_cv2",
                "[OpenCV (cv2) is required for the built-in player]\nUse the \"↗ Open file\" button.",
                "#ffcc00",
            )
            self._set_video_placeholder(tr(*self._vid_ph_spec[:2]), color="#ffcc00")
            return

        cap, fps, total_f = open_video_capture_for_playback(cv2, fpath, vid_meta=vid)
        if cap is None:
            self._vid_ph_spec = (f"ui.{ns}.vid_ph.open_err", "[Failed to open video file]", "#ff6666")
            self._set_video_placeholder(tr(*self._vid_ph_spec[:2]), color="#ff6666")
            return

        self._vid_cap = cap
        self._vid_path = fpath
        self._vid_fps = fps
        self._vid_total_frames = total_f

        seek_sec = float(override_seek_sec if override_seek_sec is not None else vid.get("seek_sec", 0.0))
        self._seek_video_sec(seek_sec)

    def _seek_video_sec(self, sec: float):
        if self._vid_cap is None or cv2 is None:
            return
        ret, frame, landed_idx, updated_tot = seek_video_capture(
            self._vid_cap,
            cv2,
            self._vid_fps,
            self._vid_total_frames,
            target_sec=max(0.0, float(sec)),
        )
        if ret and frame is not None:
            self._vid_total_frames = updated_tot
            self._vid_curr_frame = landed_idx
            self._render_video_frame(frame)
            self._update_vid_time_ui()

    def _seek_video_frame(self, frame_idx: int):
        if self._vid_cap is None or cv2 is None:
            return
        ret, frame, landed_idx, updated_tot = seek_video_capture(
            self._vid_cap,
            cv2,
            self._vid_fps,
            self._vid_total_frames,
            target_frame=int(frame_idx),
        )
        if ret and frame is not None:
            self._vid_total_frames = updated_tot
            self._vid_curr_frame = landed_idx
            self._render_video_frame(frame)
            self._update_vid_time_ui()

    def _on_vid_slider_press(self, event=None):
        self._vid_slider_dragging = True

    def _on_vid_slider_release(self, event=None):
        self._vid_slider_dragging = False
        if self._vid_slider_seek_after_id is not None:
            try:
                self.win.after_cancel(self._vid_slider_seek_after_id)
            except Exception:
                pass
            self._vid_slider_seek_after_id = None
        if self._vid_slider_pending_idx is not None:
            idx = self._vid_slider_pending_idx
            self._vid_slider_pending_idx = None
            if idx != self._vid_curr_frame:
                self._seek_video_frame(idx)
        if self._pending_live_refresh and not self._is_live_refresh_blocked():
            self._schedule_pending_live_refresh(delay_ms=100)

    def _on_vid_slider_move(self, val_str):
        if self._vid_updating_slider or self._vid_cap is None:
            return
        try:
            idx = int(float(val_str))
        except Exception:
            return
        if idx != self._vid_curr_frame:
            self._vid_slider_pending_idx = idx
            if self._vid_slider_seek_after_id is not None:
                try:
                    self.win.after_cancel(self._vid_slider_seek_after_id)
                except Exception:
                    pass
                self._vid_slider_seek_after_id = None
            try:
                self._vid_slider_seek_after_id = self.win.after(55, self._run_debounced_vid_seek)
            except Exception:
                pass

    def _run_debounced_vid_seek(self):
        self._vid_slider_seek_after_id = None
        if self._is_closing or self._vid_cap is None:
            return
        idx = self._vid_slider_pending_idx
        self._vid_slider_pending_idx = None
        if idx is not None and idx != self._vid_curr_frame:
            self._seek_video_frame(idx)

    def _toggle_vid_play(self):
        if self._vid_cap is None:
            return
        if self._vid_playing:
            self._vid_playing = False
            if self._vid_after_id is not None:
                try:
                    self.win.after_cancel(self._vid_after_id)
                except Exception:
                    pass
                self._vid_after_id = None
            self.btn_vid_play.configure(text="▶", bg="#28a745")
        else:
            if self._vid_curr_frame >= max(1, self._vid_total_frames - 1):
                self._seek_video_frame(0)
            self._vid_playing = True
            self.btn_vid_play.configure(text="⏸", bg="#d97706")
            self._schedule_vid_tick(16)

    def _cycle_vid_speed(self):
        speeds = [1, 2, 4]
        self._vid_speed = speeds[(speeds.index(self._vid_speed) + 1) % len(speeds)] if self._vid_speed in speeds else 1
        self.btn_vid_speed.configure(text=f"{self._vid_speed}x")

    def _schedule_vid_tick(self, delay_ms=None):
        if self._vid_after_id is not None:
            try:
                self.win.after_cancel(self._vid_after_id)
            except Exception:
                pass
            self._vid_after_id = None
        if not self._vid_playing or self._is_closing:
            return
        if delay_ms is None:
            rate = self._vid_fps * (2 if self._vid_speed >= 2 else 1)
            delay_ms = max(16, int(round(1000.0 / max(1.0, rate))))
        self._vid_after_id = self.win.after(delay_ms, self._vid_player_tick)

    def _vid_player_tick(self):
        self._vid_after_id = None
        if not self._vid_playing or self._vid_cap is None or self._is_closing:
            return
        t0 = time.perf_counter()
        step = 2 if self._vid_speed >= 4 else 1
        for _ in range(step - 1):
            if not self._vid_cap.grab():
                break
            self._vid_curr_frame += 1
        ret, frame = self._vid_cap.read()
        if not ret or frame is None:
            self._vid_playing = False
            self.btn_vid_play.configure(text="▶", bg="#28a745")
            return
        pos_f = float(self._vid_cap.get(cv2.CAP_PROP_POS_FRAMES) or 0.0) if cv2 is not None else 0.0
        if pos_f >= 1.0:
            self._vid_curr_frame = max(0, int(round(pos_f)) - 1)
        else:
            self._vid_curr_frame += 1
        if self._vid_curr_frame >= self._vid_total_frames:
            self._vid_total_frames = self._vid_curr_frame + 1
        self._render_video_frame(frame)
        self._update_vid_time_ui()

        rate = self._vid_fps * (2 if self._vid_speed >= 2 else 1)
        target_ms = 1000.0 / max(1.0, rate)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._schedule_vid_tick(max(12, int(round(target_ms - elapsed_ms))))

    # ------------------------------------------------------------------
    # Навігація до відео та зовнішнє відкриття файлів
    # ------------------------------------------------------------------
    def _on_jump_to_matching_video(self):
        ns = self._BROWSER_I18N_NS
        item = self._current_item
        if not item or item.get("kind") == "video":
            return
        match = self._find_matching_video_for_event(item["event"])
        if not match:
            self._enter_modal()
            try:
                messagebox.showinfo(
                    tr(f"ui.{ns}.no_video.title", "Video not found"),
                    tr(f"ui.{ns}.no_video.msg", "No saved video segment matches this timestamp."),
                    parent=self.win,
                )
            finally:
                self._exit_modal(schedule_flush=True)
            return
        vid, seek_sec = match
        target_key = f"video::{vid['path']}"
        if self.kind_filter_var.get() not in ("all", "video"):
            self.kind_filter_var.set("all")
            self._update_filter_buttons_style()
            self._rebuild_timeline(reload_media=False, preserve_scroll=True)

        self._tl_tree_syncing = True
        try:
            for iid, t_item in self._tree_item_map.items():
                if t_item.get("item_key") == target_key:
                    parent_iid = self.tl_tree.parent(iid)
                    if parent_iid:
                        self.tl_tree.item(parent_iid, open=True)
                    self.tl_tree.selection_set(iid)
                    self.tl_tree.focus(iid)
                    self.tl_tree.see(iid)
                    self._show_timeline_item(t_item, override_seek_sec=seek_sec)
                    return
        finally:
            self._tl_tree_syncing = False

    def _get_current_file_path(self) -> str:
        item = self._current_item
        if not item:
            return ""
        if item["kind"] == "video":
            return str((item.get("video") or {}).get("path") or "")
        ev = item.get("event") or {}
        if item["kind"] == "screen":
            return str(ev.get("full_path") or ev.get("crop_path") or "")
        return str(ev.get("crop_path") or "")

    def _open_item_external(self):
        fpath = self._get_current_file_path()
        if not fpath or not os.path.exists(fpath):
            return
        try:
            if sys.platform == "win32":
                os.startfile(fpath)
            else:
                subprocess.Popen(["xdg-open", fpath])
        except Exception:
            pass

    def _open_item_folder(self):
        fpath = self._get_current_file_path()
        if not fpath:
            return
        folder = os.path.dirname(fpath)
        if not os.path.exists(folder):
            return
        try:
            if sys.platform == "win32" and os.path.exists(fpath):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(fpath)])
            elif sys.platform == "win32":
                os.startfile(folder)
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception:
            pass

    def focus(self):
        try:
            if self.win.state() == "iconic":
                self.win.state("normal")
            self.win.deiconify()
            self.win.lift()
            self.win.focus_force()
        except Exception:
            pass

    def _close_browser_base(self):
        self._is_closing = True
        for attr in (
            "_init_refresh_after_id",
            "_notify_after_id",
            "_pending_flush_after_id",
            "_ui_poll_after_id",
            "_search_debounce_id",
        ):
            aid = getattr(self, attr, None)
            if aid is not None:
                try:
                    self.win.after_cancel(aid)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._stop_video_player()
        self._thumb_cache.clear()
        self._crop_preview_tk = None
        self._screen_preview_tk = None
        self._hdr_thumb_tk = None
