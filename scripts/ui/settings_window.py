import os
import sys
import uuid
import copy
import queue
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from scripts.core.i18n import (
    DEFAULT_LANGUAGE,
    get_language,
    get_language_label,
    normalize_language_code,
    set_language,
    tr,
)
from scripts.core.config_manager import (
    make_monitor_entry,
    make_default_camera_modules,
    ensure_monitor_hierarchy,
    ConfigManager,
)
from scripts.ui.helpers import (
    WindowGeometryTracker,
    ScrollableFrame,
    HelpButton,
    close_active_help_popover,
    ensure_clam_theme,
    configure_dark_combobox_style,
    format_geometry_str,
    format_pos_str,
)
from scripts.ui.settings import (
    EVT_TREE_SELECT,
    _get_ai_backend_choices,
    _get_hw_decode_choices,
    _get_resize_choices,
    _get_grid_mode_choices,
    _clamp_int,
    _clamp_float,
    _matches_condition,
    GeneralPagesMixin,
    HardwarePageMixin,
    AutosetupDialogMixin,
    CameraPagesMixin,
    _open_copy_modules_modal,
)


class SettingsWindow(GeneralPagesMixin, HardwarePageMixin, AutosetupDialogMixin, CameraPagesMixin):
    """
    Незалежне вікно налаштувань із деревом розділів зліва, динамічними картками модулів
    із ModuleRegistry, телеметрією заліза, станом бібліотек та довідкою '?' біля кожного параметра.
    """
    def __init__(
        self,
        master,
        cfg_mgr: ConfigManager,
        hw_monitor,
        camera_manager,
        registry,
        on_apply_cb=None,
        on_close_cb=None,
        on_refresh_modules_cb=None,
        on_restart_app_cb=None,
    ):
        self.master = master
        self.cfg_mgr = cfg_mgr
        self.hw_monitor = hw_monitor
        self.camera_manager = camera_manager
        self.registry = registry
        self.on_apply_cb = on_apply_cb
        self.on_close_cb = on_close_cb
        self.on_refresh_modules_cb = on_refresh_modules_cb
        self.on_restart_app_cb = on_restart_app_cb

        self.draft = self.cfg_mgr.get_snapshot()
        self._is_closing = False
        self._current_node_id = "general"
        self._page_committers = []
        self._telemetry_after_id = None
        self._telemetry_poll_gen = 0
        self._telemetry_in_flight = False
        self._cached_hw_live_metrics = None
        self._telemetry_labels = {}
        self._hw_widget_vars = {}
        self._caps_container = None
        self._caps_summary_lbl = None
        self._hw_restart_bar = None
        self._hw_auto_box = None
        self._hw_auto_note = None
        self._inspected_ai_mode = None
        self._mode_tiles_frame = None
        self._mode_tile_widgets = {}
        self._mode_detail_frame = None
        self._mode_setup_pb = None
        self._mode_setup_lbl = None
        self._mode_setup_status = None
        self._hw_details_frame = None
        self._hw_details_expanded = False
        self._dir_dialog_open = False
        self._syncing_ai_backend_var = False
        self._ort_installing = False
        self._cuda_downloading = False
        self._autosetup_running = False
        self._autosetup_dlg = None
        self._autosetup_dlg_state = None
        self._active_pwd_dlg = None
        self._last_caps = None
        self._last_cuda_status = None
        self._tree_syncing = False
        self._lang_var = None
        self._lang_combo = None
        self._footer_is_default = True
        self._btn_cancel = None
        self._btn_save_close = None
        self._btn_apply = None
        self._lbl_nav_header = None
        self._ui_queue = queue.SimpleQueue()
        self._ui_poll_after_id = None

        self.win = tk.Toplevel(master)
        self.win.title(tr("ui.settings.window_title", "System Settings — ANPR Multi-Cam NVR"))
        self.win.configure(bg="#14141b")
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        self._build_ui()

        self.geom_tracker = WindowGeometryTracker(
            self.win,
            get_geom_cb=lambda: self.cfg_mgr.get_window_geometry("settings"),
            set_geom_cb=lambda g: self.cfg_mgr.set_window_geometry("settings", g),
            min_w=860,
            min_h=560,
            default_geom={"left": 100, "top": 60, "width": 1080, "height": 740, "maximized": False},
        )

        self._drain_ui_queue()
        self._rebuild_nav_tree(select_id="general")
        self._start_async_caps_probe(force=False)

    def _drain_ui_queue(self):
        if self._is_closing:
            return
        while True:
            try:
                cb, args = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                cb(*args)
            except Exception:
                pass
        if not self._is_closing:
            try:
                if self.win.winfo_exists():
                    self._ui_poll_after_id = self.win.after(25, self._drain_ui_queue)
            except Exception:
                pass

    def focus(self):
        try:
            if str(self.win.state()) == "iconic":
                self.win.deiconify()
            self.win.lift()
            self.win.focus_force()
        except Exception:
            pass

    def _build_ui(self):
        style = ensure_clam_theme(self.win)
        style.configure(
            "SettingsNav.Treeview",
            background="#1a1c26",
            foreground="#e2e6f3",
            fieldbackground="#1a1c26",
            font=("Segoe UI", 10),
            rowheight=30,
            borderwidth=0,
        )
        style.map(
            "SettingsNav.Treeview",
            background=[("selected", "#007acc")],
            foreground=[("selected", "#ffffff")],
        )
        configure_dark_combobox_style(
            self.win,
            style_name="SettingsDark.TCombobox",
            field_bg="#232635",
            hover_field_bg="#2a2e42",
            btn_bg="#2c3044",
            btn_hover_bg="#363b52",
            fg="#ffffff",
            arrow_color="#00e5ff",
            border_color="#2e3347",
        )
        style.configure("SettingsDark.Horizontal.TProgressbar", troughcolor="#252836", background="#00e5ff")

        footer = tk.Frame(self.win, bg="#1b1d27", padx=14, pady=10, highlightthickness=1, highlightbackground="#2b2e3d")
        footer.pack(side=tk.BOTTOM, fill=tk.X)

        self._btn_cancel = tk.Button(
            footer,
            text=tr("ui.common.cancel", "Cancel"),
            command=self.close,
            bg="#353849",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        )
        self._btn_cancel.pack(side=tk.RIGHT, padx=(6, 0))

        self._btn_save_close = tk.Button(
            footer,
            text=tr("ui.settings.btn_save_close", "✅ Save & Close"),
            command=self._save_and_close,
            bg="#28a745",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=16,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        )
        self._btn_save_close.pack(side=tk.RIGHT, padx=6)

        self._btn_apply = tk.Button(
            footer,
            text=tr("ui.settings.btn_apply", "💾 Apply"),
            command=self._apply_changes,
            bg="#007acc",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=16,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        )
        self._btn_apply.pack(side=tk.RIGHT, padx=6)

        self.footer_status_lbl = tk.Label(
            footer,
            text=tr("ui.settings.footer_default", "Editing configuration (changes take effect after clicking 'Apply')"),
            fg="#9ba3b8",
            bg="#1b1d27",
            font=("Segoe UI", 9),
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=340,
        )
        self.footer_status_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self._bind_auto_wrap(self.footer_status_lbl, initial=340, min_wrap=200)

        body = tk.Frame(self.win, bg="#14141b")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        nav_frame = tk.Frame(body, bg="#1a1c26", width=260, highlightthickness=1, highlightbackground="#282b3a")
        nav_frame.pack(side=tk.LEFT, fill=tk.Y)
        nav_frame.pack_propagate(False)

        self._lbl_nav_header = tk.Label(
            nav_frame,
            text=tr("ui.settings.nav_header", "SETTINGS SECTIONS"),
            fg="#00e5ff",
            bg="#202331",
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
            padx=12,
            pady=10,
        )
        self._lbl_nav_header.pack(fill=tk.X)

        self.nav_tree = ttk.Treeview(nav_frame, style="SettingsNav.Treeview", show="tree", selectmode="browse")
        self.nav_tree.pack(fill=tk.BOTH, expand=True, padx=4, pady=6)
        self._nav_drag = {"iid": None, "active": False, "x": 0, "y": 0}
        self.nav_tree.bind(EVT_TREE_SELECT, self._on_tree_select)
        self.nav_tree.bind("<ButtonPress-1>", self._on_nav_drag_start, add="+")
        self.nav_tree.bind("<B1-Motion>", self._on_nav_drag_motion, add="+")
        self.nav_tree.bind("<ButtonRelease-1>", self._on_nav_drag_end, add="+")
        self.nav_tree.bind("<Button-3>", self._on_nav_right_click, add="+")
        self.nav_tree.bind("<F2>", lambda _e: self._rename_selected_camera_group(), add="+")
        self.nav_tree.bind("<<TreeviewOpen>>", lambda _e: self._on_nav_toggle_open(True), add="+")
        self.nav_tree.bind("<<TreeviewClose>>", lambda _e: self._on_nav_toggle_open(False), add="+")

        self.right_container = tk.Frame(body, bg="#161720")
        self.right_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.scroll_panel = ScrollableFrame(self.right_container, bg="#161720")
        self.scroll_panel.pack(fill=tk.BOTH, expand=True)
        self.content_frame = self.scroll_panel.inner

    def _set_footer_status(self, text: str, fg: str = "#9ba3b8", is_default: bool = False):
        self._footer_is_default = bool(is_default)
        try:
            if getattr(self, "footer_status_lbl", None) is not None and self.footer_status_lbl.winfo_exists():
                self.footer_status_lbl.configure(text=text, fg=fg)
        except Exception:
            pass

    def apply_language(self):
        if self._is_closing:
            return
        try:
            if not self.win.winfo_exists():
                return
        except Exception:
            return

        self._commit_current_page()
        try:
            caps = self.hw_monitor.relocalize_cached_caps()
            if isinstance(caps, dict):
                self._last_caps = caps
                if caps.get("cuda_libraries"):
                    self._last_cuda_status = caps.get("cuda_libraries")
        except Exception:
            pass

        try:
            self.win.title(tr("ui.settings.window_title", "System Settings — ANPR Multi-Cam NVR"))
            if self._lbl_nav_header is not None and self._lbl_nav_header.winfo_exists():
                self._lbl_nav_header.configure(text=tr("ui.settings.nav_header", "SETTINGS SECTIONS"))
            if self._btn_cancel is not None and self._btn_cancel.winfo_exists():
                self._btn_cancel.configure(text=tr("ui.common.cancel", "Cancel"))
            if self._btn_save_close is not None and self._btn_save_close.winfo_exists():
                self._btn_save_close.configure(text=tr("ui.settings.btn_save_close", "✅ Save & Close"))
            if self._btn_apply is not None and self._btn_apply.winfo_exists():
                self._btn_apply.configure(text=tr("ui.settings.btn_apply", "💾 Apply"))
            if self._footer_is_default:
                self._set_footer_status(
                    tr("ui.settings.footer_default", "Editing configuration (changes take effect after clicking 'Apply')"),
                    fg="#9ba3b8",
                    is_default=True,
                )
        except Exception:
            pass

        self._rebuild_nav_tree(select_id=self._current_node_id, preserve_scroll=True)

    def on_external_language_changed(self, lang_code: str):
        if self._is_closing:
            return
        self._commit_current_page()
        norm = normalize_language_code(lang_code) or get_language()
        self.draft.setdefault("general", {})["language"] = norm
        if self._lang_var is not None:
            try:
                self._lang_var.set(get_language_label(norm))
            except Exception:
                pass
        self.apply_language()

    def _rebuild_nav_tree(self, select_id=None, preserve_scroll: bool = False):
        self._tree_syncing = True
        try:
            self.nav_tree.delete(*self.nav_tree.get_children())
            self.nav_tree.insert("", "end", iid="general", text=tr("ui.settings.nav.general", "  ⚙ General"))
            self.nav_tree.insert("", "end", iid="hardware", text=tr("ui.settings.nav.hardware", "  ⚡ Hardware & Graphics"))
            self.nav_tree.insert("", "end", iid="modules", text=tr("ui.settings.nav.modules", "  🧩 Modules & Libraries"))
            cams_node = self.nav_tree.insert("", "end", iid="cameras_root", text=tr("ui.settings.nav.cameras", "  📹 Cameras"), open=True)

            ensure_monitor_hierarchy(self.draft)
            monitors = sorted(
                [m for m in (self.draft.get("camera_monitors") or []) if isinstance(m, dict) and m.get("id")],
                key=lambda m: int(m.get("tree_order", 0) or 0),
            )
            groups = [g for g in (self.draft.get("camera_groups") or []) if isinstance(g, dict) and g.get("id")]
            grp_ids_set = {str(g["id"]) for g in groups}
            cams_list = self.draft.get("cameras") or []
            disabled_suf = tr("ui.settings.nav.cam_disabled_suf", " (disabled)")

            def _render_children(mon_id: str, parent_gid: str, parent_iid: str, visited: set):
                items = []
                for g_idx, g in enumerate(groups):
                    if str(g.get("monitor_id") or "") != mon_id:
                        continue
                    p_id = str(g.get("parent_id") or "")
                    if p_id not in grp_ids_set:
                        p_id = ""
                    if p_id == parent_gid:
                        items.append((int(g.get("tree_order", g_idx) or 0), 0, g_idx, "grp", g))
                for c_idx, cam in enumerate(cams_list):
                    if str(cam.get("monitor_id") or "") != mon_id:
                        continue
                    c_gid = str(cam.get("group_id") or "")
                    if c_gid not in grp_ids_set:
                        c_gid = ""
                    if c_gid == parent_gid:
                        items.append((int(cam.get("tree_order", c_idx) or 0), 1, c_idx, "cam", cam))
                items.sort(key=lambda x: (x[0], x[1], x[2]))

                for _ord, _kord, idx, kind, obj in items:
                    if kind == "grp":
                        gid = str(obj["id"])
                        if gid in visited:
                            continue
                        visited.add(gid)
                        g_name = str(obj.get("name") or tr("ui.settings.cams.group_default", "Folder"))
                        g_open = bool(obj.get("open", True))
                        giid = self.nav_tree.insert(parent_iid, "end", iid=f"grp:{gid}", text=f"  📁 {g_name}", open=g_open)
                        _render_children(mon_id, gid, giid, visited)
                    else:
                        uid = obj["uuid"]
                        name = str(obj.get("name") or tr("camera.default_numbered", "Camera {num}", num=idx + 1))
                        prefix = "●" if obj.get("enabled", True) else "⏸"
                        suffix = "" if obj.get("enabled", True) else disabled_suf
                        self.nav_tree.insert(parent_iid, "end", iid=f"cam:{uid}", text=f"  {prefix} {name}{suffix}")

            for m_idx, mon in enumerate(monitors):
                mid = str(mon["id"])
                m_name = str(mon.get("name") or tr("ui.settings.cams.monitor_default", "Monitor {num}", num=m_idx + 1))
                m_open = bool(mon.get("open", True))
                miid = self.nav_tree.insert(cams_node, "end", iid=f"mon:{mid}", text=f"  🖥 {m_name}", open=m_open)
                _render_children(mid, "", miid, set())

            target = select_id or self._current_node_id
            if target and self.nav_tree.exists(target):
                self.nav_tree.selection_set(target)
                self.nav_tree.focus(target)
                self.nav_tree.see(target)
            elif self.nav_tree.exists("general"):
                self.nav_tree.selection_set("general")
                target = "general"
        finally:
            self._tree_syncing = False

        if target:
            self._show_page(target, preserve_scroll=preserve_scroll)

    def _on_tree_select(self, event=None):
        if self._tree_syncing:
            return
        sel = self.nav_tree.selection()
        if not sel:
            return
        node_id = sel[0]
        if node_id != self._current_node_id:
            self._commit_current_page()
            self._show_page(node_id)

    # ------------------------------------------------------------------
    # Дерево камер (монітори, групи / гілки, Drag & Drop, перейменування)
    # ------------------------------------------------------------------
    def _default_monitor_id(self) -> str:
        ensure_monitor_hierarchy(self.draft)
        mons = sorted(
            [m for m in (self.draft.get("camera_monitors") or []) if isinstance(m, dict) and m.get("id")],
            key=lambda m: int(m.get("tree_order", 0) or 0),
        )
        return str(mons[0]["id"]) if mons else ""

    def _next_tree_order(self, parent_gid: str = "", monitor_id: str = "") -> int:
        max_ord = -1
        pgid = str(parent_gid or "")
        mid = str(monitor_id or "")
        if not pgid and not mid:
            for m in (self.draft.get("camera_monitors") or []):
                if isinstance(m, dict):
                    try:
                        max_ord = max(max_ord, int(m.get("tree_order", 0) or 0))
                    except Exception:
                        pass
            return max_ord + 1

        for g in (self.draft.get("camera_groups") or []):
            if not isinstance(g, dict):
                continue
            if pgid:
                match = str(g.get("parent_id") or "") == pgid
            else:
                match = (not str(g.get("parent_id") or "")) and str(g.get("monitor_id") or "") == mid
            if match:
                try:
                    max_ord = max(max_ord, int(g.get("tree_order", 0) or 0))
                except Exception:
                    pass
        for c in (self.draft.get("cameras") or []):
            if pgid:
                match = str(c.get("group_id") or "") == pgid
            else:
                match = (not str(c.get("group_id") or "")) and str(c.get("monitor_id") or "") == mid
            if match:
                try:
                    max_ord = max(max_ord, int(c.get("tree_order", 0) or 0))
                except Exception:
                    pass
        return max_ord + 1

    def _on_nav_toggle_open(self, is_open: bool):
        iid = str(self.nav_tree.focus() or "")
        if iid.startswith("mon:"):
            mid = iid.split("mon:", 1)[1]
            for m in (self.draft.get("camera_monitors") or []):
                if isinstance(m, dict) and str(m.get("id")) == mid:
                    m["open"] = bool(is_open)
                    break
            return
        if not iid.startswith("grp:"):
            return
        gid = iid.split("grp:", 1)[1]
        for g in (self.draft.get("camera_groups") or []):
            if isinstance(g, dict) and str(g.get("id")) == gid:
                g["open"] = bool(is_open)
                break

    def _ask_dark_string(self, title: str, prompt: str, initialvalue: str = ""):
        res = {"val": None}
        dlg = tk.Toplevel(self.win)
        dlg.title(title)
        dlg.configure(bg="#181818")
        dlg.resizable(False, False)
        dlg.transient(self.win)
        dlg.grab_set()

        w, h = 380, 155
        try:
            px, py = self.win.winfo_pointerxy()
            dlg.geometry(format_geometry_str(px - w // 2, py + 12, w, h))
        except Exception:
            dlg.geometry(f"{w}x{h}")

        frm = tk.Frame(dlg, bg="#181818", padx=18, pady=16)
        frm.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            frm, text=prompt, bg="#181818", fg="#f3f3f3",
            font=("Segoe UI", 10, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        var = tk.StringVar(value=str(initialvalue or ""))
        ent = tk.Entry(
            frm, textvariable=var, bg="#252836", fg="#ffffff",
            insertbackground="#ffffff", relief=tk.FLAT,
            highlightthickness=1, highlightbackground="#3a3f54", highlightcolor="#007acc",
            font=("Segoe UI", 10),
        )
        ent.pack(fill=tk.X, ipady=5, pady=(0, 14))

        btns = tk.Frame(frm, bg="#181818")
        btns.pack(fill=tk.X)

        def _ok(_e=None):
            res["val"] = var.get()
            dlg.destroy()

        def _cancel(_e=None):
            res["val"] = None
            dlg.destroy()

        tk.Button(
            btns, text=tr("ui.common.cancel", "Cancel"), command=_cancel,
            bg="#2d2d2d", fg="#e5e5e5", relief=tk.FLAT, font=("Segoe UI", 9), padx=12, pady=5, cursor="hand2",
        ).pack(side=tk.RIGHT)
        tk.Button(
            btns, text="OK", command=_ok,
            bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=16, pady=5, cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(0, 8))

        dlg.bind("<Return>", _ok)
        dlg.bind("<Escape>", _cancel)
        dlg.protocol("WM_DELETE_WINDOW", _cancel)
        ent.focus_set()
        ent.selection_range(0, tk.END)
        self.win.wait_window(dlg)
        return res["val"]

    def _create_monitor(self):
        self._commit_current_page()
        ensure_monitor_hierarchy(self.draft)
        mons = self.draft.setdefault("camera_monitors", [])
        default_name = tr("ui.settings.cams.monitor_default", "Monitor {num}", num=len(mons) + 1)
        name = self._ask_dark_string(
            tr("ui.settings.cams.monitor_new_title", "New Monitor"),
            tr("ui.settings.cams.monitor_new_prompt", "Enter monitor name:"),
            initialvalue=default_name,
        )
        if not name or not str(name).strip():
            return
        mon = make_monitor_entry(
            name=str(name).strip(),
            mon_id=uuid.uuid4().hex[:8],
            open_state=True,
            tree_order=self._next_tree_order(),
        )
        mons.append(mon)
        self._rebuild_nav_tree(select_id=f"mon:{mon['id']}", preserve_scroll=True)

    def _rename_monitor(self, mid: str):
        self._commit_current_page()
        mons = self.draft.get("camera_monitors") or []
        mon = next((m for m in mons if isinstance(m, dict) and str(m.get("id")) == str(mid)), None)
        if mon is None:
            return
        new_name = self._ask_dark_string(
            tr("ui.settings.cams.monitor_ren_title", "Rename Monitor"),
            tr("ui.settings.cams.monitor_ren_prompt", "New monitor name:"),
            initialvalue=str(mon.get("name") or ""),
        )
        if not new_name or not str(new_name).strip():
            return
        mon["name"] = str(new_name).strip()
        self._rebuild_nav_tree(select_id=f"mon:{mid}", preserve_scroll=True)

    def _delete_monitor(self, mid: str):
        self._commit_current_page()
        ensure_monitor_hierarchy(self.draft)
        mons = self.draft.get("camera_monitors") or []
        if len(mons) <= 1:
            messagebox.showwarning(
                tr("ui.common.warning", "Warning"),
                tr("ui.settings.cams.min_one_monitor_warn", "At least 1 monitor must remain in the system."),
                parent=self.win,
            )
            return
        mon = next((m for m in mons if isinstance(m, dict) and str(m.get("id")) == str(mid)), None)
        if mon is None:
            return
        other_mons = [m for m in mons if isinstance(m, dict) and str(m.get("id")) != str(mid)]
        dest_mon = other_mons[0]

        groups = self.draft.get("camera_groups") or []
        cams = self.draft.get("cameras") or []
        grps_in_mon = [g for g in groups if isinstance(g, dict) and str(g.get("monitor_id") or "") == str(mid)]
        cams_in_mon = [c for c in cams if str(c.get("monitor_id") or "") == str(mid)]

        action = "move"
        if cams_in_mon or grps_in_mon:
            choice = {"val": None}
            dlg = tk.Toplevel(self.win)
            dlg.title(tr("ui.settings.cams.btn_del_monitor", "Delete monitor"))
            dlg.configure(bg="#181818")
            dlg.resizable(False, False)
            dlg.transient(self.win)
            dlg.grab_set()
            try:
                px, py = self.win.winfo_pointerxy()
                dlg.geometry(format_pos_str(px - 140, py + 12))
            except Exception:
                pass

            frm = tk.Frame(dlg, bg="#181818", padx=18, pady=16)
            frm.pack(fill=tk.BOTH, expand=True)
            tk.Label(
                frm,
                text=tr(
                    "ui.settings.cams.del_monitor_prompt",
                    "Monitor '{name}' contains {n} camera(s). What should be done with them?",
                    name=str(mon.get("name") or ""),
                    n=len(cams_in_mon),
                ),
                bg="#181818", fg="#f3f3f3", font=("Segoe UI", 10, "bold"), anchor="w",
            ).pack(fill=tk.X, pady=(0, 12))

            btns = tk.Frame(frm, bg="#181818")
            btns.pack(fill=tk.X)

            def _pick(val):
                choice["val"] = val
                dlg.destroy()

            tk.Button(
                btns,
                text=tr("ui.settings.cams.del_monitor_move", "Move to '{target}'", target=str(dest_mon.get("name") or "Monitor 1")),
                command=lambda: _pick("move"),
                bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=5, cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))
            if cams_in_mon:
                tk.Button(
                    btns,
                    text=tr("ui.settings.cams.del_group_delete_cams", "Delete cameras"),
                    command=lambda: _pick("delete"),
                    bg="#64262b", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=5, cursor="hand2",
                ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                btns, text=tr("ui.common.cancel", "Cancel"),
                command=lambda: _pick(None),
                bg="#2d2d2d", fg="#e5e5e5", relief=tk.FLAT, font=("Segoe UI", 9), padx=10, pady=5, cursor="hand2",
            ).pack(side=tk.LEFT)

            dlg.bind("<Escape>", lambda _e: _pick(None))
            dlg.protocol("WM_DELETE_WINDOW", lambda: _pick(None))
            self.win.wait_window(dlg)
            if choice["val"] is None:
                return
            action = choice["val"]

        if action == "delete":
            remaining = [c for c in cams if str(c.get("monitor_id") or "") != str(mid)]
            if not remaining:
                messagebox.showwarning(
                    tr("ui.common.warning", "Warning"),
                    tr("ui.settings.cams.min_one_warn", "At least 1 camera must remain in the system."),
                    parent=self.win,
                )
                return
            self.draft["cameras"] = remaining
            self.draft["camera_groups"] = [g for g in groups if not (isinstance(g, dict) and str(g.get("monitor_id") or "") == str(mid))]
        else:
            dest_mid = str(dest_mon["id"])
            for g in groups:
                if isinstance(g, dict) and str(g.get("monitor_id") or "") == str(mid):
                    g["monitor_id"] = dest_mid
            for c in cams:
                if str(c.get("monitor_id") or "") == str(mid):
                    c["monitor_id"] = dest_mid

        self.draft["camera_monitors"] = [m for m in mons if not (isinstance(m, dict) and str(m.get("id")) == str(mid))]
        self._sync_cameras_order_from_tree()
        self._rebuild_nav_tree(select_id=f"mon:{dest_mon['id']}", preserve_scroll=True)

    def _set_cameras_enabled_in_monitor(self, mid: str, enabled: bool):
        self._commit_current_page()
        cams = self.draft.get("cameras") or []
        for c in cams:
            if str(c.get("monitor_id") or "") == str(mid):
                c["enabled"] = bool(enabled)
        self._rebuild_nav_tree(select_id=self._current_node_id or f"mon:{mid}", preserve_scroll=True)

    def _create_camera_group(self, parent_gid: str = "", monitor_id: str = ""):
        self._commit_current_page()
        name = self._ask_dark_string(
            tr("ui.settings.cams.group_new_title", "New Tree Branch"),
            tr("ui.settings.cams.group_new_prompt", "Enter branch name:"),
        )
        if not name or not str(name).strip():
            return
        gid = uuid.uuid4().hex[:8]
        pgid = str(parent_gid or "")
        groups = self.draft.setdefault("camera_groups", [])
        mid = str(monitor_id or "")
        if pgid:
            pgrp = next((g for g in groups if isinstance(g, dict) and str(g.get("id")) == pgid), None)
            if pgrp is not None:
                mid = str(pgrp.get("monitor_id") or mid)
        if not mid:
            mid = self._default_monitor_id()
        groups.append({
            "id": gid,
            "name": str(name).strip(),
            "parent_id": pgid,
            "monitor_id": mid,
            "open": True,
            "tree_order": self._next_tree_order(pgid, mid),
        })
        self._rebuild_nav_tree(select_id=f"grp:{gid}", preserve_scroll=True)

    def _rename_camera_group(self, gid: str):
        self._commit_current_page()
        groups = self.draft.get("camera_groups") or []
        grp = next((g for g in groups if isinstance(g, dict) and str(g.get("id")) == str(gid)), None)
        if grp is None:
            return
        new_name = self._ask_dark_string(
            tr("ui.settings.cams.group_ren_title", "Rename Branch"),
            tr("ui.settings.cams.group_ren_prompt", "New branch name:"),
            initialvalue=str(grp.get("name") or ""),
        )
        if not new_name or not str(new_name).strip():
            return
        grp["name"] = str(new_name).strip()
        self._rebuild_nav_tree(select_id=f"grp:{gid}", preserve_scroll=True)

    def _rename_camera(self, cam_uuid: str):
        self._commit_current_page()
        cam = next((c for c in (self.draft.get("cameras") or []) if c.get("uuid") == cam_uuid), None)
        if cam is None:
            return
        new_name = self._ask_dark_string(
            tr("ui.settings.cams.cam_ren_title", "Rename Camera"),
            tr("ui.settings.cams.cam_ren_prompt", "New camera name:"),
            initialvalue=str(cam.get("name") or ""),
        )
        if not new_name or not str(new_name).strip():
            return
        cam["name"] = str(new_name).strip()
        self._rebuild_nav_tree(select_id=self._current_node_id or f"cam:{cam_uuid}", preserve_scroll=True)

    def _delete_camera(self, cam_uuid: str):
        self._commit_current_page()
        clist = self.draft.get("cameras") or []
        cam = next((c for c in clist if c.get("uuid") == cam_uuid), None)
        if cam is None:
            return
        if len(clist) <= 1:
            messagebox.showwarning(
                tr("ui.common.warning", "Warning"),
                tr("ui.settings.cams.min_one_warn", "At least 1 camera must remain in the system."),
                parent=self.win,
            )
            return
        cname = str(cam.get("name") or "")
        if messagebox.askyesno(
            tr("ui.settings.cams.del_title", "Delete Camera"),
            tr(
                "ui.settings.cams.del_confirm",
                "Remove camera '{name}' from the list?\n(Archive files on disk will remain intact).",
                name=cname,
            ),
            parent=self.win,
        ):
            self.draft["cameras"] = [c for c in clist if c.get("uuid") != cam_uuid]
            self._sync_cameras_order_from_tree()
            target = self._current_node_id
            if target == f"cam:{cam_uuid}":
                gid = str(cam.get("group_id") or "")
                mid = str(cam.get("monitor_id") or "")
                target = f"grp:{gid}" if gid else (f"mon:{mid}" if mid else "cameras_root")
            self._rebuild_nav_tree(select_id=target or "cameras_root", preserve_scroll=True)

    def _delete_camera_group(self, gid: str):
        self._commit_current_page()
        groups = self.draft.get("camera_groups") or []
        grp = next((g for g in groups if isinstance(g, dict) and str(g.get("id")) == str(gid)), None)
        if grp is None:
            return
        parent_gid = str(grp.get("parent_id") or "")
        mon_id = str(grp.get("monitor_id") or "") or self._default_monitor_id()

        children_map = {}
        for g in groups:
            if isinstance(g, dict) and g.get("id"):
                children_map.setdefault(str(g.get("parent_id") or ""), []).append(str(g["id"]))
        subtree_gids = set()
        stack = [str(gid)]
        while stack:
            cur = stack.pop()
            if cur in subtree_gids:
                continue
            subtree_gids.add(cur)
            stack.extend(children_map.get(cur, []))

        cams = self.draft.get("cameras") or []
        cams_in_branch = [c for c in cams if str(c.get("group_id") or "") in subtree_gids]

        action = "parent" if parent_gid else "root"
        if cams_in_branch:
            choice = {"val": None}
            dlg = tk.Toplevel(self.win)
            dlg.title(tr("ui.settings.cams.btn_del_group", "Delete branch"))
            dlg.configure(bg="#181818")
            dlg.resizable(False, False)
            dlg.transient(self.win)
            dlg.grab_set()
            try:
                px, py = self.win.winfo_pointerxy()
                dlg.geometry(format_pos_str(px - 140, py + 12))
            except Exception:
                pass

            frm = tk.Frame(dlg, bg="#181818", padx=18, pady=16)
            frm.pack(fill=tk.BOTH, expand=True)
            tk.Label(
                frm,
                text=tr(
                    "ui.settings.cams.del_group_prompt",
                    "Branch '{name}' contains {n} camera(s). What should be done with them?",
                    name=str(grp.get("name") or ""),
                    n=len(cams_in_branch),
                ),
                bg="#181818", fg="#f3f3f3", font=("Segoe UI", 10, "bold"), anchor="w",
            ).pack(fill=tk.X, pady=(0, 12))

            btns = tk.Frame(frm, bg="#181818")
            btns.pack(fill=tk.X)

            def _pick(val):
                choice["val"] = val
                dlg.destroy()

            if parent_gid:
                tk.Button(
                    btns, text=tr("ui.settings.cams.del_group_move_parent", "Move to parent branch"),
                    command=lambda: _pick("parent"),
                    bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=5, cursor="hand2",
                ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                btns, text=tr("ui.settings.cams.del_group_move_root", "Move to root list"),
                command=lambda: _pick("root"),
                bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=5, cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                btns, text=tr("ui.settings.cams.del_group_delete_cams", "Delete cameras"),
                command=lambda: _pick("delete"),
                bg="#64262b", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=5, cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                btns, text=tr("ui.common.cancel", "Cancel"),
                command=lambda: _pick(None),
                bg="#2d2d2d", fg="#e5e5e5", relief=tk.FLAT, font=("Segoe UI", 9), padx=10, pady=5, cursor="hand2",
            ).pack(side=tk.LEFT)

            dlg.bind("<Escape>", lambda _e: _pick(None))
            dlg.protocol("WM_DELETE_WINDOW", lambda: _pick(None))
            self.win.wait_window(dlg)
            if choice["val"] is None:
                return
            action = choice["val"]

        if action == "delete":
            remaining = [c for c in cams if str(c.get("group_id") or "") not in subtree_gids]
            if not remaining:
                messagebox.showwarning(
                    tr("ui.common.warning", "Warning"),
                    tr("ui.settings.cams.min_one_warn", "At least 1 camera must remain in the system."),
                    parent=self.win,
                )
                return
            self.draft["cameras"] = remaining
            self.draft["camera_groups"] = [g for g in groups if not (isinstance(g, dict) and str(g.get("id")) in subtree_gids)]
        else:
            dest_gid = parent_gid if (action == "parent" and parent_gid) else ""
            for g in groups:
                if isinstance(g, dict) and str(g.get("parent_id") or "") == str(gid):
                    g["parent_id"] = dest_gid
                    g["monitor_id"] = mon_id
            for c in cams:
                if str(c.get("group_id") or "") == str(gid):
                    c["group_id"] = dest_gid
                    c["monitor_id"] = mon_id
            self.draft["camera_groups"] = [g for g in groups if not (isinstance(g, dict) and str(g.get("id")) == str(gid))]

        self._sync_cameras_order_from_tree()
        target = f"grp:{parent_gid}" if parent_gid else (f"mon:{mon_id}" if mon_id else "cameras_root")
        self._rebuild_nav_tree(select_id=target, preserve_scroll=True)

    def _rename_selected_camera_group(self):
        sel = self.nav_tree.selection()
        if not sel:
            return
        iid = str(sel[0])
        if iid.startswith("grp:"):
            self._rename_camera_group(iid.split("grp:", 1)[1])

    def _set_cameras_enabled_in_group(self, gid: str, enabled: bool):
        self._commit_current_page()
        cams = self.draft.get("cameras") or []
        if not gid:
            for c in cams:
                c["enabled"] = bool(enabled)
        else:
            groups = self.draft.get("camera_groups") or []
            children_map = {}
            for g in groups:
                if isinstance(g, dict) and g.get("id"):
                    children_map.setdefault(str(g.get("parent_id") or ""), []).append(str(g["id"]))
            target_gids = set()
            stack = [str(gid)]
            while stack:
                cur = stack.pop()
                if cur in target_gids:
                    continue
                target_gids.add(cur)
                stack.extend(children_map.get(cur, []))
            for c in cams:
                if str(c.get("group_id") or "") in target_gids:
                    c["enabled"] = bool(enabled)
        self._rebuild_nav_tree(select_id=self._current_node_id or "cameras_root", preserve_scroll=True)

    def _on_nav_right_click(self, event):
        iid = self.nav_tree.identify_row(event.y)
        if not iid:
            return
        iid = str(iid)
        if not (iid == "cameras_root" or iid.startswith("mon:") or iid.startswith("grp:") or iid.startswith("cam:")):
            return
        try:
            self.nav_tree.selection_set(iid)
        except Exception:
            pass

        menu = tk.Menu(self.win, tearoff=0, bg="#252836", fg="#ffffff", activebackground="#007acc", activeforeground="#ffffff")
        if iid == "cameras_root":
            menu.add_command(
                label=tr("ui.settings.cams.btn_start_all", "▶ Start all"),
                command=lambda: self._set_cameras_enabled_in_group("", True),
            )
            menu.add_command(
                label=tr("ui.settings.cams.btn_stop_all", "⏹ Stop all"),
                command=lambda: self._set_cameras_enabled_in_group("", False),
            )
            menu.add_separator()
            menu.add_command(
                label=tr("ui.settings.cams.btn_new_monitor", "🖥 New monitor"),
                command=self._create_monitor,
            )
        elif iid.startswith("mon:"):
            mid = iid.split("mon:", 1)[1]
            menu.add_command(
                label=tr("ui.settings.cams.btn_start_monitor", "▶ Start all in monitor"),
                command=lambda m=mid: self._set_cameras_enabled_in_monitor(m, True),
            )
            menu.add_command(
                label=tr("ui.settings.cams.btn_stop_monitor", "⏹ Stop all in monitor"),
                command=lambda m=mid: self._set_cameras_enabled_in_monitor(m, False),
            )
            menu.add_separator()
            menu.add_command(
                label=tr("ui.settings.cams.btn_new_group", "📁 New branch"),
                command=lambda m=mid: self._create_camera_group("", monitor_id=m),
            )
            menu.add_command(
                label=tr("ui.settings.cams.btn_ren_monitor", "✏ Rename monitor"),
                command=lambda m=mid: self._rename_monitor(m),
            )
            menu.add_separator()
            menu.add_command(
                label=tr("ui.settings.cams.btn_del_monitor", "🗑 Delete monitor"),
                command=lambda m=mid: self._delete_monitor(m),
            )
        elif iid.startswith("grp:"):
            gid = iid.split("grp:", 1)[1]
            menu.add_command(
                label=tr("ui.settings.cams.btn_start_branch", "▶ Start all in branch"),
                command=lambda g=gid: self._set_cameras_enabled_in_group(g, True),
            )
            menu.add_command(
                label=tr("ui.settings.cams.btn_stop_branch", "⏹ Stop all in branch"),
                command=lambda g=gid: self._set_cameras_enabled_in_group(g, False),
            )
            menu.add_separator()
            menu.add_command(
                label=tr("ui.settings.cams.btn_new_sub_group", "📁 New sub-branch"),
                command=lambda g=gid: self._create_camera_group(g),
            )
            menu.add_command(
                label=tr("ui.settings.cams.btn_ren_group", "✏ Rename branch"),
                command=lambda g=gid: self._rename_camera_group(g),
            )
            menu.add_separator()
            menu.add_command(
                label=tr("ui.settings.cams.btn_del_group", "🗑 Delete branch"),
                command=lambda g=gid: self._delete_camera_group(g),
            )
        elif iid.startswith("cam:"):
            uid = iid.split("cam:", 1)[1]
            cam = next((c for c in (self.draft.get("cameras") or []) if c.get("uuid") == uid), None)
            if cam is not None:
                is_on = bool(cam.get("enabled", True))
                menu.add_command(
                    label=tr("ui.settings.cams.btn_stop", "⏹ Stop") if is_on else tr("ui.settings.cams.btn_start", "▶ Start"),
                    command=lambda c=cam: (self._commit_current_page(), c.__setitem__("enabled", not bool(c.get("enabled", True))), self._rebuild_nav_tree(select_id=f"cam:{c['uuid']}", preserve_scroll=True)),
                )
                menu.add_command(
                    label=tr("ui.settings.cams.btn_rename_cam", "✏ Rename camera"),
                    command=lambda u=uid: self._rename_camera(u),
                )
            if cam is not None and str(cam.get("group_id") or ""):
                menu.add_command(
                    label=tr("ui.settings.cams.btn_move_monitor_root", "⬆ Move to monitor root"),
                    command=lambda c=cam: (self._commit_current_page(), c.__setitem__("group_id", ""), self._rebuild_nav_tree(select_id=f"cam:{c['uuid']}", preserve_scroll=True)),
                )
            cam_mid = str(cam.get("monitor_id") or "") if cam is not None else self._default_monitor_id()
            menu.add_command(
                label=tr("ui.settings.cams.btn_new_group", "📁 New branch"),
                command=lambda m=cam_mid: self._create_camera_group("", monitor_id=m),
            )
            if cam is not None:
                menu.add_separator()
                menu.add_command(
                    label=tr("ui.settings.cams.btn_del_cam", "🗑 Delete camera"),
                    command=lambda u=uid: self._delete_camera(u),
                )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _on_nav_drag_start(self, event):
        iid = self.nav_tree.identify_row(event.y)
        if iid and (str(iid).startswith("mon:") or str(iid).startswith("cam:") or str(iid).startswith("grp:")):
            self._nav_drag = {"iid": str(iid), "active": False, "x": event.x, "y": event.y}
        else:
            self._nav_drag = {"iid": None, "active": False, "x": 0, "y": 0}

    def _on_nav_drag_motion(self, event):
        drag_iid = self._nav_drag.get("iid")
        if not drag_iid:
            return
        if not self._nav_drag["active"]:
            if abs(event.x - self._nav_drag["x"]) > 5 or abs(event.y - self._nav_drag["y"]) > 5:
                self._nav_drag["active"] = True
                try:
                    self.nav_tree.configure(cursor="fleur")
                except Exception:
                    pass
        if self._nav_drag["active"]:
            target = self.nav_tree.identify_row(event.y)
            if target:
                try:
                    self.nav_tree.see(target)
                except Exception:
                    pass

    def _sync_cameras_order_from_tree(self):
        """Оновлює порядок self.draft['cameras'] у точному порядку обходу дерева (DFS) зверху вниз."""
        ensure_monitor_hierarchy(self.draft)
        monitors = sorted(
            [m for m in (self.draft.get("camera_monitors") or []) if isinstance(m, dict) and m.get("id")],
            key=lambda m: int(m.get("tree_order", 0) or 0),
        )
        groups = [g for g in (self.draft.get("camera_groups") or []) if isinstance(g, dict) and g.get("id")]
        grp_ids_set = {str(g["id"]) for g in groups}
        cams_list = list(self.draft.get("cameras") or [])
        ordered_cams = []
        seen_uids = set()

        def _walk(mon_id: str, parent_gid: str, visited_g: set):
            items = []
            for g_idx, g in enumerate(groups):
                if str(g.get("monitor_id") or "") != mon_id:
                    continue
                p_id = str(g.get("parent_id") or "")
                if p_id not in grp_ids_set:
                    p_id = ""
                if p_id == parent_gid:
                    items.append((int(g.get("tree_order", g_idx) or 0), 0, g_idx, "grp", g))
            for c_idx, cam in enumerate(cams_list):
                if str(cam.get("monitor_id") or "") != mon_id:
                    continue
                c_gid = str(cam.get("group_id") or "")
                if c_gid not in grp_ids_set:
                    c_gid = ""
                if c_gid == parent_gid:
                    items.append((int(cam.get("tree_order", c_idx) or 0), 1, c_idx, "cam", cam))
            items.sort(key=lambda x: (x[0], x[1], x[2]))
            for _ord, _kord, _idx, kind, obj in items:
                if kind == "grp":
                    gid = str(obj["id"])
                    if gid in visited_g:
                        continue
                    visited_g.add(gid)
                    _walk(mon_id, gid, visited_g)
                else:
                    uid = obj.get("uuid")
                    if uid not in seen_uids:
                        seen_uids.add(uid)
                        ordered_cams.append(obj)

        for mon in monitors:
            _walk(str(mon["id"]), "", set())
        for c in cams_list:
            if c.get("uuid") not in seen_uids:
                ordered_cams.append(c)
        self.draft["cameras"] = ordered_cams

    def _set_subtree_monitor(self, root_gid: str, target_mid: str):
        groups = [g for g in (self.draft.get("camera_groups") or []) if isinstance(g, dict) and g.get("id")]
        children_map = {}
        for g in groups:
            children_map.setdefault(str(g.get("parent_id") or ""), []).append(g)
        subtree_gids = set()
        stack = [str(root_gid)]
        while stack:
            cur = stack.pop()
            if cur in subtree_gids:
                continue
            subtree_gids.add(cur)
            for g in groups:
                if str(g.get("id")) == cur:
                    g["monitor_id"] = target_mid
            for ch in children_map.get(cur, []):
                stack.append(str(ch["id"]))
        for c in (self.draft.get("cameras") or []):
            if str(c.get("group_id") or "") in subtree_gids:
                c["monitor_id"] = target_mid

    def _reorder_monitors(self, drag_mon: dict, before_mon=None):
        mons = [m for m in (self.draft.get("camera_monitors") or []) if isinstance(m, dict) and m.get("id")]
        others = sorted(
            [m for m in mons if m is not drag_mon],
            key=lambda m: int(m.get("tree_order", 0) or 0),
        )
        if before_mon is not None and before_mon in others:
            idx = others.index(before_mon)
            others.insert(idx, drag_mon)
        else:
            others.append(drag_mon)
        for idx, m in enumerate(others):
            m["tree_order"] = idx
        self.draft["camera_monitors"] = others
        self._sync_cameras_order_from_tree()

    def _reorder_tree_children(self, target_mid: str, parent_gid: str, drag_kind: str, drag_obj: dict, before_obj=None):
        groups = [g for g in (self.draft.get("camera_groups") or []) if isinstance(g, dict) and g.get("id")]
        grp_ids_set = {str(g["id"]) for g in groups}
        cams_list = self.draft.get("cameras") or []

        if drag_kind == "cam":
            drag_obj["group_id"] = parent_gid
            drag_obj["monitor_id"] = target_mid
        else:
            drag_obj["parent_id"] = parent_gid
            drag_obj["monitor_id"] = target_mid
            self._set_subtree_monitor(str(drag_obj.get("id") or ""), target_mid)

        siblings = []
        for g_idx, g in enumerate(groups):
            if g is drag_obj or str(g.get("monitor_id") or "") != target_mid:
                continue
            p_id = str(g.get("parent_id") or "")
            if p_id not in grp_ids_set:
                p_id = ""
            if p_id == parent_gid:
                siblings.append((int(g.get("tree_order", g_idx) or 0), 0, g_idx, g))
        for c_idx, cam in enumerate(cams_list):
            if cam is drag_obj or str(cam.get("monitor_id") or "") != target_mid:
                continue
            c_gid = str(cam.get("group_id") or "")
            if c_gid not in grp_ids_set:
                c_gid = ""
            if c_gid == parent_gid:
                siblings.append((int(cam.get("tree_order", c_idx) or 0), 1, c_idx, cam))
        siblings.sort(key=lambda x: (x[0], x[1], x[2]))

        ordered_objs = [x[3] for x in siblings]
        if before_obj is not None and before_obj in ordered_objs:
            idx = ordered_objs.index(before_obj)
            ordered_objs.insert(idx, drag_obj)
        else:
            ordered_objs.append(drag_obj)

        for idx, obj in enumerate(ordered_objs):
            obj["tree_order"] = idx

        self._sync_cameras_order_from_tree()

    def _on_nav_drag_end(self, event):
        drag_iid = self._nav_drag.get("iid")
        was_active = bool(self._nav_drag.get("active"))
        self._nav_drag = {"iid": None, "active": False, "x": 0, "y": 0}
        try:
            self.nav_tree.configure(cursor="")
        except Exception:
            pass
        if not drag_iid or not was_active:
            return

        target_iid = self.nav_tree.identify_row(event.y)
        if not target_iid or target_iid == drag_iid:
            return
        self._commit_current_page()
        target_iid = str(target_iid)

        mons = [m for m in (self.draft.get("camera_monitors") or []) if isinstance(m, dict) and m.get("id")]
        cams = self.draft.get("cameras") or []
        groups = [g for g in (self.draft.get("camera_groups") or []) if isinstance(g, dict) and g.get("id")]

        if drag_iid.startswith("mon:"):
            src_mid = drag_iid.split("mon:", 1)[1]
            src_mon = next((m for m in mons if str(m.get("id")) == src_mid), None)
            if src_mon is None:
                return
            if target_iid == "cameras_root":
                self._reorder_monitors(src_mon, before_mon=None)
            elif target_iid.startswith("mon:"):
                tgt_mid = target_iid.split("mon:", 1)[1]
                tgt_mon = next((m for m in mons if str(m.get("id")) == tgt_mid), None)
                if tgt_mon is None:
                    return
                self._reorder_monitors(src_mon, before_mon=tgt_mon)
            else:
                return
            self._rebuild_nav_tree(select_id=drag_iid, preserve_scroll=True)
            return

        if drag_iid.startswith("cam:"):
            src_uid = drag_iid.split("cam:", 1)[1]
            src_cam = next((c for c in cams if c.get("uuid") == src_uid), None)
            if src_cam is None:
                return
            if target_iid.startswith("mon:"):
                tgt_mid = target_iid.split("mon:", 1)[1]
                self._reorder_tree_children(tgt_mid, "", "cam", src_cam, before_obj=None)
            elif target_iid.startswith("grp:"):
                tgt_gid = target_iid.split("grp:", 1)[1]
                tgt_grp = next((g for g in groups if str(g.get("id")) == tgt_gid), None)
                if tgt_grp is None:
                    return
                tgt_mid = str(tgt_grp.get("monitor_id") or "") or self._default_monitor_id()
                self._reorder_tree_children(tgt_mid, tgt_gid, "cam", src_cam, before_obj=None)
            elif target_iid.startswith("cam:"):
                tgt_uid = target_iid.split("cam:", 1)[1]
                tgt_cam = next((c for c in cams if c.get("uuid") == tgt_uid), None)
                if tgt_cam is not None:
                    tgt_mid = str(tgt_cam.get("monitor_id") or "") or self._default_monitor_id()
                    self._reorder_tree_children(tgt_mid, str(tgt_cam.get("group_id") or ""), "cam", src_cam, before_obj=tgt_cam)
            else:
                return
            self._rebuild_nav_tree(select_id=drag_iid, preserve_scroll=True)

        elif drag_iid.startswith("grp:"):
            src_gid = drag_iid.split("grp:", 1)[1]
            src_grp = next((g for g in groups if str(g.get("id")) == src_gid), None)
            if src_grp is None:
                return
            if target_iid.startswith("mon:"):
                tgt_mid = target_iid.split("mon:", 1)[1]
                self._reorder_tree_children(tgt_mid, "", "grp", src_grp, before_obj=None)
            elif target_iid.startswith("grp:"):
                tgt_gid = target_iid.split("grp:", 1)[1]
                tgt_grp = next((g for g in groups if str(g.get("id")) == tgt_gid), None)
                if tgt_grp is None:
                    return
                grp_map = {str(g.get("id")): str(g.get("parent_id") or "") for g in groups}
                cur = tgt_gid
                is_cycle = False
                while cur:
                    if cur == src_gid:
                        is_cycle = True
                        break
                    cur = grp_map.get(cur, "")
                if is_cycle:
                    return
                tgt_mid = str(tgt_grp.get("monitor_id") or "") or self._default_monitor_id()
                self._reorder_tree_children(tgt_mid, tgt_gid, "grp", src_grp, before_obj=None)
            elif target_iid.startswith("cam:"):
                tgt_uid = target_iid.split("cam:", 1)[1]
                tgt_cam = next((c for c in cams if c.get("uuid") == tgt_uid), None)
                if tgt_cam is not None:
                    tgt_parent_gid = str(tgt_cam.get("group_id") or "")
                    grp_map = {str(g.get("id")): str(g.get("parent_id") or "") for g in groups}
                    cur = tgt_parent_gid
                    is_cycle = False
                    while cur:
                        if cur == src_gid:
                            is_cycle = True
                            break
                        cur = grp_map.get(cur, "")
                    if is_cycle:
                        return
                    tgt_mid = str(tgt_cam.get("monitor_id") or "") or self._default_monitor_id()
                    self._reorder_tree_children(tgt_mid, tgt_parent_gid, "grp", src_grp, before_obj=tgt_cam)
            else:
                return
            self._rebuild_nav_tree(select_id=drag_iid, preserve_scroll=True)

    def _commit_current_page(self):
        for fn in list(self._page_committers):
            try:
                fn()
            except Exception:
                pass

    def _clear_content(self, reset_scroll: bool = True):
        close_active_help_popover()
        self._cancel_telemetry_timer()
        self._page_committers.clear()
        self._telemetry_labels.clear()
        self._hw_widget_vars.clear()
        self._lang_var = None
        self._lang_combo = None
        self._caps_container = None
        self._caps_summary_lbl = None
        self._hw_restart_bar = None
        self._hw_auto_box = None
        self._mode_tiles_frame = None
        self._mode_tile_widgets = {}
        self._mode_detail_frame = None
        self._mode_setup_pb = None
        self._mode_setup_lbl = None
        self._hw_details_frame = None
        focused = None
        try:
            focused = self.win.focus_get()
        except Exception:
            focused = None
        focus_inside = (
            focused is not None
            and (focused == self.content_frame or str(focused).startswith(str(self.content_frame) + "."))
        )
        for child in list(self.content_frame.winfo_children()):
            child.destroy()
        if focus_inside:
            try:
                self.scroll_panel.canvas.focus_set()
            except Exception:
                pass
        if reset_scroll:
            try:
                self.scroll_panel.canvas.yview_moveto(0.0)
            except Exception:
                pass

    def _show_page(self, node_id: str, preserve_scroll: bool = False):
        self._current_node_id = node_id

        def _build():
            self._clear_content(reset_scroll=not preserve_scroll)
            pad = tk.Frame(self.content_frame, bg="#161720", padx=20, pady=16)
            pad.pack(fill=tk.BOTH, expand=True)

            if node_id == "general":
                self._build_page_general(pad)
            elif node_id == "hardware":
                self._build_page_hardware(pad)
            elif node_id == "modules":
                self._build_page_modules(pad)
            elif node_id == "cameras_root":
                self._build_page_cameras_root(pad, filter_monitor_id=None, filter_group_id=None)
            elif node_id.startswith("mon:"):
                self._build_page_cameras_root(pad, filter_monitor_id=node_id.split("mon:", 1)[1], filter_group_id=None)
            elif node_id.startswith("grp:"):
                self._build_page_cameras_root(pad, filter_monitor_id=None, filter_group_id=node_id.split("grp:", 1)[1])
            elif node_id.startswith("cam:"):
                uid = node_id.split("cam:", 1)[1]
                self._build_page_single_camera(pad, uid)

        if preserve_scroll and self.scroll_panel is not None:
            self.scroll_panel.preserve_scroll_during(_build)
        else:
            _build()

    def on_modules_reloaded(self):
        """Оновлює чернетку під нові модулі без втрати поточних правок користувача та перемальовує дерево."""
        if self._is_closing:
            return
        try:
            self._commit_current_page()
            reg_mods = make_default_camera_modules(registry=self.registry)
            tpl_mods = self.draft.setdefault("default_camera_modules", {})
            for mid, def_cfg in reg_mods.items():
                sec = tpl_mods.setdefault(mid, {})
                for k, v in def_cfg.items():
                    sec.setdefault(k, copy.deepcopy(v))

            for cam in self.draft.get("cameras") or []:
                cmods = cam.setdefault("modules", {})
                for mid, def_cfg in reg_mods.items():
                    sec = cmods.setdefault(mid, {})
                    for k, v in def_cfg.items():
                        sec.setdefault(k, copy.deepcopy(v))

            target = self._current_node_id
            self._rebuild_nav_tree(select_id=target, preserve_scroll=(target == self._current_node_id))
        except Exception as e:
            print(f"[SettingsWindow on_modules_reloaded]: {e}")

    def on_cuda_libraries_updated(self, caps=None, cuda_status=None):
        """Оновлює панель режимів AI та стан CUDA після фонового завантаження DLL."""
        if self._is_closing:
            return
        if caps is not None:
            self._last_caps = caps
            if cuda_status is None:
                cuda_status = caps.get("cuda_libraries")
        if cuda_status is not None:
            self._last_cuda_status = cuda_status
            if isinstance(self._last_caps, dict):
                self._last_caps["cuda_libraries"] = cuda_status
        if self._current_node_id == "hardware" and self._caps_container is not None:
            if self._last_caps is not None:
                try:
                    self._render_caps_matrix(self._last_caps)
                except Exception:
                    pass
            else:
                self._start_async_caps_probe(force=False)

    @classmethod
    def _bind_tile_click(cls, widget, callback, skip_types=()):
        if skip_types and isinstance(widget, skip_types):
            return
        try:
            widget.bind("<Button-1>", lambda e: callback(), add="+")
        except Exception:
            pass
        for ch in widget.winfo_children():
            cls._bind_tile_click(ch, callback, skip_types=skip_types)

    def _is_draft_operator_mode(self) -> bool:
        try:
            gen = (self.draft or {}).get("general") or {}
            return str(gen.get("operation_mode", "server")).strip().lower() == "operator"
        except Exception:
            return False

    def _get_effective_archive_root(self) -> str:
        raw_arch = str(((self.draft or {}).get("general") or {}).get("archive_root") or "").strip()
        if not raw_arch:
            return self.cfg_mgr.get_archive_root()
        if os.path.isabs(raw_arch):
            return os.path.normpath(raw_arch)
        return os.path.normpath(os.path.join(self.cfg_mgr.base_dir, raw_arch))

    @staticmethod
    def _is_path_on_mount(path_str: str, mount: str) -> bool:
        if not path_str or not mount:
            return False
        a_norm = os.path.normcase(os.path.abspath(path_str))
        m_norm = os.path.normcase(os.path.abspath(mount))
        m_prefix = m_norm if m_norm.endswith(os.sep) else (m_norm + os.sep)
        m_exact = m_norm.rstrip(os.sep) if len(m_norm.rstrip(os.sep)) > 2 else m_prefix
        return a_norm == m_exact or a_norm.startswith(m_prefix)

    def _ask_archive_folder(self, initialdir: str = "", ask_fn=None):
        if getattr(self, "_dir_dialog_open", False):
            return None
        self._dir_dialog_open = True
        try:
            init = str(initialdir or "").strip() or self._get_effective_archive_root() or self.cfg_mgr.base_dir
            picker = ask_fn or filedialog.askdirectory
            chosen = picker(
                parent=self.win,
                initialdir=init,
                title=tr("ui.settings.disk.choose_title", "Select Archive Folder"),
            )
            return os.path.normpath(str(chosen).strip()) if chosen else None
        finally:
            self._dir_dialog_open = False

    def _choose_archive_folder_for_drive(self, mount: str = "", ask_fn=None):
        if self._is_draft_operator_mode():
            return None
        cur_arch = self._get_effective_archive_root()
        if mount and self._is_path_on_mount(cur_arch, mount) and os.path.isdir(cur_arch):
            init_dir = cur_arch
        elif mount:
            init_dir = mount
        else:
            init_dir = cur_arch if os.path.isdir(cur_arch) else self.cfg_mgr.base_dir

        chosen = self._ask_archive_folder(initialdir=init_dir, ask_fn=ask_fn)
        if not chosen:
            return None

        self.draft.setdefault("general", {})["archive_root"] = chosen
        self._set_footer_status(
            tr("ui.settings.disk.new_archive_hint", "New archive: {path} (click 'Apply')", path=chosen),
            fg="#00e5ff",
        )
        if self._current_node_id == "hardware" and self._telemetry_labels:
            self._tick_telemetry()
        return chosen

    @staticmethod
    def _layout_button_row(row_frame: tk.Frame, buttons: list):
        """Розкладає кнопки горизонтально в grid із переносом на новий рядок при вузькому вікні."""
        if not buttons:
            return
        state = {"sig": None}

        def _relayout(avail_w: int):
            if not row_frame.winfo_exists():
                return
            w = int(avail_w) if int(avail_w) > 40 else 480
            placements = []
            r_idx = 0
            c_idx = 0
            cur_x = 0
            for btn in buttons:
                if not btn.winfo_exists():
                    continue
                try:
                    bw = max(40, int(btn.winfo_reqwidth()))
                except Exception:
                    bw = 110
                pad_r = 6
                if c_idx > 0 and (cur_x + bw) > (w - 4):
                    r_idx += 1
                    c_idx = 0
                    cur_x = 0
                placements.append((btn, r_idx, c_idx))
                cur_x += bw + pad_r
                c_idx += 1
            sig = tuple((id(b), r, c) for b, r, c in placements)
            if state["sig"] == sig:
                return
            state["sig"] = sig
            for btn, r, c in placements:
                btn.grid(row=r, column=c, sticky="w", padx=(0, 6), pady=(2 if r > 0 else 0, 2))

        try:
            row_frame.update_idletasks()
            init_w = int(row_frame.winfo_width() or 0)
        except Exception:
            init_w = 0
        _relayout(init_w if init_w > 40 else 480)
        row_frame.bind("<Configure>", lambda e: _relayout(e.width), add="+")

    # ------------------------------------------------------------------
    # Допоміжні конструктори карток та полів із довідкою '?'
    # ------------------------------------------------------------------
    @staticmethod
    def _bind_auto_wrap(lbl: tk.Label, initial: int = 440, min_wrap: int = 160, pad: int = 8):
        try:
            lbl.configure(wraplength=initial)
        except Exception:
            pass

        def _on_cfg(event):
            try:
                if not lbl.winfo_exists():
                    return
                w = max(int(min_wrap), int(event.width) - int(pad))
                cur = int(float(lbl.cget("wraplength") or 0))
                if abs(cur - w) >= 4:
                    lbl.configure(wraplength=w)
            except Exception:
                pass

        lbl.bind("<Configure>", _on_cfg, add="+")
        return lbl

    @classmethod
    def _section_header(cls, parent, title: str, subtitle: str = ""):
        tk.Label(
            parent, text=title, fg="#00e5ff", bg="#161720",
            font=("Segoe UI", 14, "bold"), anchor=tk.W
        ).pack(fill=tk.X, pady=(0, 2))
        if subtitle:
            sub_lbl = tk.Label(
                parent, text=subtitle, fg="#9ba3b8", bg="#161720",
                font=("Segoe UI", 9), anchor=tk.W, wraplength=440, justify=tk.LEFT
            )
            sub_lbl.pack(fill=tk.X, pady=(0, 12))
            cls._bind_auto_wrap(sub_lbl, initial=440, min_wrap=220)
        else:
            tk.Frame(parent, bg="#161720", height=8).pack()

    @classmethod
    def _make_card(cls, parent, title: str, subtitle: str = "", bg: str = "#1c1e2a"):
        card = tk.Frame(parent, bg=bg, padx=14, pady=12, highlightthickness=1, highlightbackground="#2b2e3d")
        card.pack(fill=tk.X, pady=(0, 12))
        if title:
            tk.Label(
                card, text=title, fg="#ffffff", bg=bg,
                font=("Segoe UI", 10, "bold"), anchor=tk.W
            ).pack(fill=tk.X, pady=(0, 2 if subtitle else 8))
        if subtitle:
            sub_lbl = tk.Label(
                card, text=subtitle, fg="#8d95ab", bg=bg,
                font=("Segoe UI", 8), anchor=tk.W, wraplength=440, justify=tk.LEFT
            )
            sub_lbl.pack(fill=tk.X, pady=(0, 8))
            cls._bind_auto_wrap(sub_lbl, initial=440, min_wrap=220)
        return card

    def _add_row(self, card, label: str, help_key: str, widget_fn, label_w: int = 28, help_text: str = ""):
        bg = str(card.cget("bg"))
        row = tk.Frame(card, bg=bg)
        row.pack(fill=tk.X, pady=4)

        lbl_box = tk.Frame(row, bg=bg, width=label_w * 8)
        lbl_box.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            lbl_box, text=label, fg="#d5dae8", bg=bg, font=("Segoe UI", 9),
            anchor=tk.W, width=label_w
        ).pack(side=tk.LEFT)

        ctrl_box = tk.Frame(row, bg=bg)
        ctrl_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 6))
        ctrl = widget_fn(ctrl_box, bg)

        resolved_help = str(help_text or "").strip()
        if not resolved_help and help_key:
            resolved_help = ConfigManager.get_help_text(help_key, registry=self.registry)

        if resolved_help:
            HelpButton(
                row,
                help_text=resolved_help,
                title=label.rstrip(":"),
                bg=bg,
            ).pack(side=tk.RIGHT, padx=(4, 0))
        return row, ctrl


    def _apply_changes(self) -> bool:
        self._commit_current_page()
        try:
            self.cfg_mgr.save_data(self.draft)
        except Exception as e:
            messagebox.showerror(
                tr("ui.settings.apply_err_title", "Apply Error"),
                tr("ui.settings.apply_err_msg", "Failed to apply settings:\n{err}", err=e),
                parent=self.win,
            )
            return False
        self.draft = self.cfg_mgr.get_snapshot()

        if isinstance(self._hw_auto_note, dict):
            nv = self._hw_auto_note.get("new_vals") or {}
            saved_hw = self.draft.get("hardware") or {}
            matches_auto = bool(nv) and (
                str(saved_hw.get("ai_backend", "cpu")).strip().lower() == nv.get("ai_backend")
                and _clamp_int(saved_hw.get("ai_threads", 2), 2, 1, 8) == nv.get("ai_threads")
                and str(saved_hw.get("video_decode_mode", "cpu")).strip().lower() == nv.get("video_decode_mode")
                and bool(saved_hw.get("use_opencv_opencl", False)) == bool(nv.get("use_opencv_opencl"))
            )
            if matches_auto:
                self._hw_auto_note["pending_save"] = False
            else:
                self._hw_auto_note = None

        saved_lang = normalize_language_code((self.draft.get("general") or {}).get("language")) or DEFAULT_LANGUAGE
        prev_lang = get_language()
        lang_changed = (saved_lang != prev_lang)

        if self.on_apply_cb:
            try:
                self.on_apply_cb()
            except Exception as e:
                messagebox.showerror(
                    tr("ui.settings.apply_err_title", "Apply Error"),
                    tr("ui.settings.apply_err_msg", "Failed to apply settings:\n{err}", err=e),
                    parent=self.win,
                )
                return False

        did_self_apply_lang = False
        if saved_lang != get_language():
            set_language(saved_lang)
            try:
                self.hw_monitor.relocalize_cached_caps()
            except Exception:
                pass
            did_self_apply_lang = True

        if isinstance(self._hw_auto_note, dict):
            chosen_u = str(self._hw_auto_note.get("chosen_ai") or "cpu").upper()
            if self._hw_auto_note.get("restart_required"):
                self._hw_auto_note["headline"] = tr(
                    "ui.settings.hw.note_saved_restart",
                    "✔ Settings ({mode}) saved — restart the app to activate GPU:",
                    mode=chosen_u,
                )
            else:
                self._hw_auto_note["headline"] = tr(
                    "ui.settings.hw.note_saved_applied",
                    "✔ Selected settings ({mode}) saved and applied!",
                    mode=chosen_u,
                )

        self._set_footer_status(
            tr("ui.settings.applied_ok", "✔ Settings saved and applied!"),
            fg="#75e08b",
        )
        if did_self_apply_lang:
            self.apply_language()
        elif (not lang_changed) or isinstance(self._hw_auto_note, dict):
            self._rebuild_nav_tree(select_id=self._current_node_id, preserve_scroll=True)
        return True

    def _save_and_close(self):
        if self._apply_changes():
            self.close()

    def close(self):
        if self._is_closing:
            return
        self._is_closing = True
        close_active_help_popover()
        self._cancel_telemetry_timer()
        if isinstance(self._autosetup_dlg_state, dict):
            self._autosetup_dlg_state["cancelled"] = True
        if self._autosetup_dlg is not None:
            try:
                self._autosetup_dlg.grab_release()
            except Exception:
                pass
            try:
                self._autosetup_dlg.destroy()
            except Exception:
                pass
            self._autosetup_dlg = None
        if self._active_pwd_dlg is not None:
            try:
                self._active_pwd_dlg.grab_release()
            except Exception:
                pass
            try:
                self._active_pwd_dlg.destroy()
            except Exception:
                pass
            self._active_pwd_dlg = None
        if getattr(self, "_ui_poll_after_id", None) is not None:
            try:
                self.win.after_cancel(self._ui_poll_after_id)
            except Exception:
                pass
            self._ui_poll_after_id = None
        try:
            self.geom_tracker.close()
        except Exception:
            pass
        try:
            self.win.destroy()
        except Exception:
            pass
        if self.on_close_cb:
            try:
                self.on_close_cb()
            except Exception:
                pass

