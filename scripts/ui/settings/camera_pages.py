import os
import sys
import copy
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from scripts.core.i18n import tr
from scripts.core.config_manager import (
    DEFAULT_MONITOR_GRID,
    ConfigManager,
    make_camera_entry,
    ensure_monitor_hierarchy,
    make_default_camera_modules,
)
from scripts.core.hardware_info import (
    get_library_versions,
)
from scripts.engine.camera_manager import probe_stream_info
from scripts.ui.helpers import (
    ScrollableFrame,
    HelpButton,
    format_pos_str,
    style_dark_combobox_popdown,
)
from scripts.ui.settings.common import (
    _clamp_int,
    _clamp_float,
    _matches_condition,
)


class CameraPagesMixin:
    def _request_app_restart(self):
        if self._is_closing:
            return
        if not messagebox.askyesno(
            tr("ui.settings.restart.title", "Restart Application"),
            tr(
                "ui.settings.restart.confirm",
                "Save current draft settings and restart the application now\nto apply updated native libraries or modules?",
            ),
            parent=self.win,
        ):
            return
        self._commit_current_page()
        self.cfg_mgr.save_data(self.draft)
        if self.on_apply_cb:
            try:
                self.on_apply_cb()
            except Exception:
                pass
        if self.on_restart_app_cb:
            self.on_restart_app_cb()

    def _trigger_modules_refresh(self):
        if self._is_closing:
            return
        self._set_footer_status(
            tr("ui.settings.mods.scanning", "Scanning scripts/modules/ and checking libraries..."),
            fg="#ffcc00",
        )
        self.win.update_idletasks()
        res = None
        if self.on_refresh_modules_cb:
            try:
                res = self.on_refresh_modules_cb(force=True)
            except Exception as e:
                self._set_footer_status(
                    tr("ui.settings.mods.refresh_err", "Module refresh error: {err}", err=e),
                    fg="#ff5555",
                )
                return
        else:
            if self.registry is not None:
                res = self.registry.scan_and_load(force=True)
            self.cfg_mgr.sync_with_registry(self.registry)
            try:
                self.hw_monitor.refresh_all(force=True)
            except Exception:
                pass
            if self.registry is not None:
                try:
                    self.registry.refresh_libraries_capabilities()
                except Exception:
                    pass
            try:
                self.camera_manager.reload_from_registry(force_all=True)
            except Exception:
                pass
            self.on_modules_reloaded()

        if isinstance(res, dict):
            a = len(res.get("added") or [])
            u = len(res.get("updated") or [])
            r = len(res.get("removed") or [])
            err_n = len(res.get("errors") or {})
            if err_n:
                summary = tr(
                    "ui.settings.mods.refresh_done_err",
                    "Modules & libraries updated (+{added}, upd. {updated}, rem. {removed}, errors: {errors}).",
                    added=a,
                    updated=u,
                    removed=r,
                    errors=err_n,
                )
            else:
                summary = tr(
                    "ui.settings.mods.refresh_done_ok",
                    "Modules & libraries updated (+{added}, upd. {updated}, rem. {removed}).",
                    added=a,
                    updated=u,
                    removed=r,
                )
            self._set_footer_status(summary, fg="#ffcc00" if err_n else "#75e08b")
        else:
            self._set_footer_status(
                tr("ui.settings.mods.refresh_ok", "✔ Modules & libraries updated!"),
                fg="#75e08b",
            )

    def _open_modules_folder(self):
        mod_dir = os.path.join(self.cfg_mgr.base_dir, "scripts", "modules")
        os.makedirs(mod_dir, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(mod_dir)
            else:
                subprocess.Popen(["xdg-open", mod_dir])
        except Exception as e:
            messagebox.showerror(
                tr("ui.settings.mods.dir_title", "Modules Folder"),
                tr("ui.settings.hw.open_dir_err", "Failed to open folder:\n{path}\n{err}", path=mod_dir, err=e),
                parent=self.win,
            )

    def _build_page_modules(self, parent):
        mod_dir = os.path.join(self.cfg_mgr.base_dir, "scripts", "modules")
        self._section_header(
            parent,
            tr("ui.settings.mods.title", "🧩 Independent Modules & Library Updates"),
            tr(
                "ui.settings.mods.subtitle",
                "Modules folder: {path}\nAny new or updated .py module with the MODULE_SPEC contract is automatically loaded by the application without editing the core.",
                path=mod_dir,
            ),
        )

        # Панель дій
        act_card = self._make_card(parent, tr("ui.settings.mods.card_manage", "Plugins & Environment Management"))
        act_bg = str(act_card.cget("bg"))
        btn_bar = tk.Frame(act_card, bg=act_bg)
        btn_bar.pack(fill=tk.X)

        tk.Button(
            btn_bar,
            text=tr("ui.settings.mods.btn_refresh", "🔄 Refresh Modules & Libraries"),
            command=self._trigger_modules_refresh,
            bg="#007acc",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            btn_bar,
            text=tr("ui.settings.mods.btn_open_dir", "📂 Open Modules Folder"),
            command=self._open_modules_folder,
            bg="#2f3346",
            fg="#00e5ff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT)

        btn_bar2 = tk.Frame(act_card, bg=act_bg)
        btn_bar2.pack(fill=tk.X, pady=(6, 0))

        tk.Button(
            btn_bar2,
            text=tr("ui.settings.hw.autosetup_btn", "🚀 Full Auto-Setup (1 click)"),
            command=self._open_full_autosetup_dialog,
            bg="#1565c0",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        HelpButton(
            btn_bar2,
            title=tr("ui.settings.hw.autosetup_card", "Full System Auto-Setup (1 click)"),
            help_text=tr(
                "ui.settings.hw.autosetup_help",
                "Opens the automatic setup wizard with a plan preview and confirmation:\n1) Checks and installs missing Python dependencies (.venv);\n2) Selects and installs optimal ONNX Runtime (NVIDIA CUDA → DirectML → CPU);\n3) Checks and downloads missing CUDA / cuDNN DLLs into ./cuda/;\n4) Checks and downloads models/resources for all active modules;\n5) Tunes optimal hardware, decoding, and camera codec parameters, saves config.json and applies immediately (or prompts restart if older native .dll/.pyd files are already loaded in memory).",
            ),
            bg=act_bg,
        ).pack(side=tk.LEFT)

        # Картка 1: Завантажені й проблемні модулі
        mods_card = self._make_card(parent, tr("ui.settings.mods.card_list", "Detected Modules (scripts/modules/)"))
        m_bg = str(mods_card.cget("bg"))

        rows = self.registry.describe_modules_status() if self.registry is not None else []
        if not rows:
            tk.Label(
                mods_card,
                text=tr("ui.settings.mods.none_found", "No modules found in scripts/modules/."),
                fg="#9ba3b8",
                bg=m_bg,
                font=("Segoe UI", 9),
                anchor=tk.W,
            ).pack(fill=tk.X)
        else:
            extra_pkgs = []
            for r in rows:
                is_err = (r.get("kind") == "error")
                row_bg = "#2a171c" if is_err else "#222432"
                border_col = "#ff5555" if is_err else "#2f3346"
                box = tk.Frame(mods_card, bg=row_bg, padx=10, pady=8, highlightthickness=1, highlightbackground=border_col)
                box.pack(fill=tk.X, pady=3)

                top = tk.Frame(box, bg=row_bg)
                top.pack(fill=tk.X)
                if is_err:
                    kind_lbl = tr("ui.settings.mods.kind_error", "ERROR")
                elif r.get("kind") == "recorder":
                    kind_lbl = tr("ui.settings.mods.kind_recorder", "Video Recording")
                else:
                    kind_lbl = tr("ui.settings.mods.kind_ai", "AI Module")
                title_col = "#ff7777" if is_err else "#ffffff"
                tk.Label(
                    top,
                    text=f"{r.get('icon', '🧩')} {r.get('name', r['id'])}  (id: {r['id']}  v{r.get('version', '—')})  [{kind_lbl}]",
                    fg=title_col,
                    bg=row_bg,
                    font=("Segoe UI", 9, "bold"),
                    anchor=tk.W,
                ).pack(side=tk.LEFT)
                tk.Label(
                    top,
                    text=os.path.basename(r.get("file", "")),
                    fg="#8d95ab",
                    bg=row_bg,
                    font=("Consolas", 8),
                ).pack(side=tk.RIGHT)

                st_col = "#ff9999" if is_err else ("#75e08b" if bool(r.get("status_ok", True)) else "#ffcc00")
                st_lbl = tk.Label(
                    box,
                    text=tr("ui.settings.mods.row_status", "Status: {status}", status=r.get("status", "")),
                    fg=st_col,
                    bg=row_bg,
                    font=("Segoe UI", 8, "bold"),
                    anchor=tk.W,
                    wraplength=440,
                    justify=tk.LEFT,
                )
                st_lbl.pack(fill=tk.X, pady=(2, 0))
                self._bind_auto_wrap(st_lbl, initial=440, min_wrap=200)

                if not is_err and self.registry is not None:
                    spec = self.registry.get_spec(r["id"]) or {}
                    raw_desc = str(spec.get("description") or "").strip()
                    desc = tr(f"mod.{r['id']}.description", raw_desc) if raw_desc else ""
                    deps = spec.get("library_deps") or []
                    extra_pkgs.extend(deps)
                    if desc:
                        d_lbl = tk.Label(
                            box,
                            text=desc,
                            fg="#b8c0d4",
                            bg=row_bg,
                            font=("Segoe UI", 8),
                            anchor=tk.W,
                            wraplength=440,
                            justify=tk.LEFT,
                        )
                        d_lbl.pack(fill=tk.X, pady=(2, 0))
                        self._bind_auto_wrap(d_lbl, initial=440, min_wrap=200)
                    if deps:
                        tk.Label(
                            box,
                            text=tr("ui.settings.mods.row_deps", "Dependencies: {deps}", deps=", ".join(deps)),
                            fg="#8892aa",
                            bg=row_bg,
                            font=("Consolas", 8),
                            anchor=tk.W,
                        ).pack(fill=tk.X, pady=(2, 0))

                if is_err and r.get("error"):
                    err_lbl = tk.Label(
                        box,
                        text=str(r["error"]).strip(),
                        fg="#ffb3b3",
                        bg="#1f1014",
                        font=("Consolas", 8),
                        anchor=tk.W,
                        justify=tk.LEFT,
                        wraplength=440,
                        padx=6,
                        pady=4,
                    )
                    err_lbl.pack(fill=tk.X, pady=(4, 0))
                    self._bind_auto_wrap(err_lbl, initial=440, min_wrap=200)

        # Картка 2: Версії Python-бібліотек і виявлення потреби у перезапуску
        libs_card = self._make_card(
            parent,
            tr("ui.settings.mods.card_libs", "Python Libraries & Dynamic Capability Refresh"),
            tr(
                "ui.settings.mods.card_libs_sub",
                "Compares package versions on disk against C extensions (.pyd/.dll) already loaded in RAM.",
            ),
        )
        l_bg = str(libs_card.cget("bg"))
        lib_rows = get_library_versions(extra_pkgs=extra_pkgs)
        need_restart_ui = any(lr.get("needs_restart") for lr in lib_rows) or bool(
            (self._last_caps or {}).get("ort_restart_required")
        )

        if need_restart_ui and self.on_restart_app_cb is not None:
            tk.Button(
                btn_bar2,
                text=tr("ui.settings.hw.btn_restart_app", "♻ Restart Application"),
                command=self._request_app_restart,
                bg="#3a2f22",
                fg="#ffcc00",
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=5,
                cursor="hand2",
            ).pack(side=tk.RIGHT)

        if any(lr.get("needs_restart") for lr in lib_rows):
            alert = tk.Frame(libs_card, bg="#3b2814", padx=10, pady=8, highlightthickness=1, highlightbackground="#ffcc00")
            alert.pack(fill=tk.X, pady=(0, 8))
            al_lbl = tk.Label(
                alert,
                text=tr(
                    "ui.settings.mods.libs_restart_warn",
                    "⚠ Updated native C libraries detected on disk while an older version is already loaded in process memory.\nRestart the application to fully activate the new drivers/libraries (ONNX Runtime, OpenCV, etc.).",
                ),
                fg="#ffe082",
                bg="#3b2814",
                font=("Segoe UI", 8, "bold"),
                justify=tk.LEFT,
                anchor=tk.W,
                wraplength=280,
            )
            al_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._bind_auto_wrap(al_lbl, initial=280, min_wrap=160)
            if self.on_restart_app_cb is not None:
                tk.Button(
                    alert,
                    text=tr("ui.settings.mods.btn_restart_now", "♻ Restart Now"),
                    command=self._request_app_restart,
                    bg="#d97706",
                    fg="#ffffff",
                    relief=tk.FLAT,
                    font=("Segoe UI", 8, "bold"),
                    padx=10,
                    pady=5,
                    cursor="hand2",
                ).pack(side=tk.RIGHT, padx=(8, 0))

        hdr = tk.Frame(libs_card, bg="#252836", padx=8, pady=4)
        hdr.pack(fill=tk.X, pady=(0, 2))
        tk.Label(hdr, text=tr("ui.settings.mods.col_lib", "Library"), fg="#00e5ff", bg="#252836", font=("Segoe UI", 8, "bold"), width=24, anchor=tk.W).pack(side=tk.LEFT)
        tk.Label(hdr, text=tr("ui.settings.mods.col_disk", "On Disk"), fg="#00e5ff", bg="#252836", font=("Segoe UI", 8, "bold"), width=12, anchor=tk.W).pack(side=tk.LEFT)
        tk.Label(hdr, text=tr("ui.settings.mods.col_mem", "In Memory"), fg="#00e5ff", bg="#252836", font=("Segoe UI", 8, "bold"), width=22, anchor=tk.W).pack(side=tk.LEFT)
        tk.Label(hdr, text=tr("ui.settings.mods.col_status", "Status"), fg="#00e5ff", bg="#252836", font=("Segoe UI", 8, "bold"), anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        for lr in lib_rows:
            lrow = tk.Frame(libs_card, bg="#222432", padx=8, pady=3)
            lrow.pack(fill=tk.X, pady=1)
            skind = str(lr.get("status_kind") or "")
            if lr.get("needs_restart") or skind == "restart":
                st_c = "#ffcc00"
            elif skind == "active":
                st_c = "#75e08b"
            elif skind == "disk_only":
                st_c = "#9ee8ff"
            else:
                st_c = "#888c9e"

            tk.Label(lrow, text=lr["name"], fg="#ffffff", bg="#222432", font=("Consolas", 8, "bold"), width=24, anchor=tk.W).pack(side=tk.LEFT)
            tk.Label(lrow, text=lr["disk_version"], fg="#d5dae8", bg="#222432", font=("Consolas", 8), width=12, anchor=tk.W).pack(side=tk.LEFT)
            tk.Label(lrow, text=lr["loaded_version"], fg="#b8c0d4", bg="#222432", font=("Segoe UI", 8), width=22, anchor=tk.W).pack(side=tk.LEFT)
            tk.Label(lrow, text=lr["status"], fg=st_c, bg="#222432", font=("Segoe UI", 8, "bold"), anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        if not lib_rows:
            tk.Label(libs_card, text=tr("ui.settings.mods.no_libs", "No library data available."), fg="#888c9e", bg=l_bg).pack()

    # ------------------------------------------------------------------
    # Сторінка 5: Список усіх камер
    # ------------------------------------------------------------------
    def _build_template_modules(self) -> dict:
        base_mods = make_default_camera_modules(registry=self.registry)
        saved_tpl = self.draft.get("default_camera_modules") or {}
        merged = copy.deepcopy(base_mods)
        for mid, sec in saved_tpl.items():
            if isinstance(sec, dict):
                if isinstance(merged.get(mid), dict):
                    merged[mid].update(copy.deepcopy(sec))
                else:
                    merged[mid] = copy.deepcopy(sec)
        return merged

    def _build_page_cameras_root(self, parent, filter_monitor_id: str = None, filter_group_id: str = None):
        ensure_monitor_hierarchy(self.draft)
        target_gids = set()
        title_txt = tr("ui.settings.cams.title", "📹 Camera Management")
        active_mid = str(filter_monitor_id or "")
        if filter_group_id:
            groups = self.draft.get("camera_groups") or []
            grp_obj = next((g for g in groups if isinstance(g, dict) and str(g.get("id")) == str(filter_group_id)), None)
            if grp_obj:
                if grp_obj.get("name"):
                    title_txt = f"📁 {grp_obj['name']}"
                active_mid = str(grp_obj.get("monitor_id") or "")
            children_map = {}
            for g in groups:
                if isinstance(g, dict) and g.get("id"):
                    children_map.setdefault(str(g.get("parent_id") or ""), []).append(str(g["id"]))
            stack = [str(filter_group_id)]
            while stack:
                cur = stack.pop()
                if cur in target_gids:
                    continue
                target_gids.add(cur)
                stack.extend(children_map.get(cur, []))
        elif filter_monitor_id:
            mons = self.draft.get("camera_monitors") or []
            mon_obj = next((m for m in mons if isinstance(m, dict) and str(m.get("id")) == str(filter_monitor_id)), None)
            if mon_obj and mon_obj.get("name"):
                title_txt = f"🖥 {mon_obj['name']}"

        if not active_mid:
            active_mid = self._default_monitor_id()

        self._section_header(
            parent,
            title_txt,
            tr(
                "ui.settings.cams.subtitle",
                "Add any number of cameras. Each gets a unique UUID, its own archive folder, and an independent module set.",
            ),
        )

        bar = tk.Frame(parent, bg="#1c1e2a", padx=12, pady=8, highlightthickness=1, highlightbackground="#2b2e3d")
        bar.pack(fill=tk.X, pady=(0, 12))

        def _add_cam():
            self._commit_current_page()
            cams = self.draft.setdefault("cameras", [])
            new_idx = len(cams) + 1
            tpl = self._build_template_modules()
            new_cam = make_camera_entry(
                name=tr("camera.default_numbered", "Camera {num}", num=new_idx),
                main_source="",
                sub_source="",
                enabled=True,
                modules=tpl,
                registry=self.registry,
                group_id=filter_group_id or "",
            )
            new_cam["monitor_id"] = active_mid
            new_cam["tree_order"] = self._next_tree_order(filter_group_id or "", active_mid)
            cams.append(new_cam)
            self._sync_cameras_order_from_tree()
            self._rebuild_nav_tree(select_id=f"cam:{new_cam['uuid']}")

        if not filter_monitor_id and not filter_group_id:
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_new_monitor", "🖥 New monitor"), command=self._create_monitor,
                bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            bar, text=tr("ui.settings.cams.btn_add", "➕ Add New Camera (auto UUID)"), command=_add_cam,
            bg="#28a745", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2"
        ).pack(side=tk.LEFT, padx=(0, 8))
        if filter_monitor_id or filter_group_id:
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_new_group", "📁 New branch"),
                command=lambda: self._create_camera_group(filter_group_id or "", monitor_id=active_mid),
                bg="#2f3346", fg="#00e5ff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 8))
        if filter_monitor_id:
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_start_all", "▶ Start all"),
                command=lambda m=filter_monitor_id: self._set_cameras_enabled_in_monitor(m, True),
                bg="#1f4d36", fg="#75e08b", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_stop_all", "⏹ Stop all"),
                command=lambda m=filter_monitor_id: self._set_cameras_enabled_in_monitor(m, False),
                bg="#64262b", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 8))
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_ren_monitor", "✏ Rename monitor"),
                command=lambda m=filter_monitor_id: self._rename_monitor(m),
                bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_del_monitor", "🗑 Delete monitor"),
                command=lambda m=filter_monitor_id: self._delete_monitor(m),
                bg="#64262b", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT)
        else:
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_start_all", "▶ Start all"), command=lambda: self._set_cameras_enabled_in_group(filter_group_id or "", True),
                bg="#1f4d36", fg="#75e08b", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                bar, text=tr("ui.settings.cams.btn_stop_all", "⏹ Stop all"), command=lambda: self._set_cameras_enabled_in_group(filter_group_id or "", False),
                bg="#64262b", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 8))
            if filter_group_id:
                tk.Button(
                    bar, text=tr("ui.settings.cams.btn_ren_group", "✏ Rename branch"),
                    command=lambda gid=filter_group_id: self._rename_camera_group(gid),
                    bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=10, pady=6, cursor="hand2"
                ).pack(side=tk.LEFT)
        tk.Label(
            bar,
            text=tr("ui.settings.cams.tree_hint", "Drag cameras/branches in the left tree; right-click a camera or branch for actions."),
            fg="#8b94a8", bg="#1c1e2a", font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT, padx=(10, 0))

        if filter_monitor_id:
            mons = self.draft.get("camera_monitors") or []
            mon_obj = next((m for m in mons if isinstance(m, dict) and str(m.get("id")) == str(filter_monitor_id)), None)
            if mon_obj is not None:
                mon_grid = mon_obj.setdefault("grid", copy.deepcopy(DEFAULT_MONITOR_GRID))
                self._build_page_grid(parent, grid_dict=mon_grid)

        reg_entries = self.registry.list_modules() if self.registry is not None else []
        rec_entries = self.registry.list_modules(kind="recorder") if self.registry is not None else []

        cams = self.draft.get("cameras") or []
        cam_def_single = tr("camera.default_single", "Camera")
        for idx, cam in enumerate(cams):
            if filter_group_id and str(cam.get("group_id") or "") not in target_gids:
                continue
            if filter_monitor_id and str(cam.get("monitor_id") or "") != str(filter_monitor_id):
                continue
            uid = cam["uuid"]
            mods = cam.get("modules") or {}

            badges = []
            for ent in reg_entries:
                mid = ent["id"]
                if (mods.get(mid) or {}).get("on", False):
                    badges.append(tr(f"mod.{mid}.name", ent["spec"].get("name", mid)))
            mod_txt = ", ".join(badges) if badges else tr("ui.settings.cams.no_active_mods", "No active modules")

            rec_parts = []
            for ent in rec_entries:
                mid = ent["id"]
                msec = mods.get(mid) or {}
                rec_disp = tr(f"mod.{mid}.name", ent["spec"].get("name", mid))
                if msec.get("codec"):
                    rec_parts.append(f"{rec_disp}: {msec.get('codec')}")
                elif msec.get("on", False):
                    rec_parts.append(tr("ui.settings.cams.rec_on", "{name}: on", name=rec_disp))
            rec_txt = "  |  " + ", ".join(rec_parts) if rec_parts else ""

            card = tk.Frame(parent, bg="#1c1e2a", padx=12, pady=10, highlightthickness=1, highlightbackground="#2b2e3d")
            card.pack(fill=tk.X, pady=4)

            top = tk.Frame(card, bg="#1c1e2a")
            top.pack(fill=tk.X)
            en_col = "#75e08b" if cam.get("enabled", True) else "#888c9e"
            en_txt = (
                tr("ui.settings.cams.status_active", "ACTIVE")
                if cam.get("enabled", True)
                else tr("ui.settings.cams.status_disabled", "DISABLED")
            )
            cam_disp = cam.get("name") or cam_def_single
            tk.Label(top, text=f"#{idx + 1}  {cam_disp}  [{en_txt}]", fg=en_col, bg="#1c1e2a", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
            tk.Label(top, text=f"UUID: {uid}", fg="#888c9e", bg="#1c1e2a", font=("Consolas", 8)).pack(side=tk.RIGHT)

            sub_disp = cam.get("sub_source") or tr("ui.settings.cams.sub_scaled_main", "(scaled Main)")
            tk.Label(
                card,
                text=tr(
                    "ui.settings.cams.sources_line",
                    "Main: {main}   |   Sub (grid): {sub}",
                    main=cam.get("main_source") or "—",
                    sub=sub_disp,
                ),
                fg="#c8d0e4", bg="#1c1e2a", font=("Segoe UI", 8), anchor=tk.W
            ).pack(fill=tk.X, pady=(4, 2))
            tk.Label(
                card,
                text=tr("ui.settings.cams.modules_line", "Modules: {mods}{rec}", mods=mod_txt, rec=rec_txt),
                fg="#00e5ff", bg="#1c1e2a", font=("Segoe UI", 8), anchor=tk.W
            ).pack(fill=tk.X, pady=(0, 6))

            actions = tk.Frame(card, bg="#1c1e2a")
            actions.pack(fill=tk.X)

            is_cam_on = bool(cam.get("enabled", True))
            def _toggle_cam_stream(c_ref=cam):
                self._commit_current_page()
                c_ref["enabled"] = not bool(c_ref.get("enabled", True))
                self._rebuild_nav_tree(select_id=self._current_node_id or "cameras_root", preserve_scroll=True)

            tk.Button(
                actions,
                text=tr("ui.settings.cams.btn_stop", "⏹ Stop") if is_cam_on else tr("ui.settings.cams.btn_start", "▶ Start"),
                command=_toggle_cam_stream,
                bg="#64262b" if is_cam_on else "#1f4d36",
                fg="#ffffff" if is_cam_on else "#75e08b",
                relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Button(
                actions, text=tr("ui.settings.cams.btn_configure", "⚙ Configure"),
                command=lambda u=uid: self._select_nav_node(f"cam:{u}"),
                bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2"
            ).pack(side=tk.LEFT, padx=(0, 6))

            def _dup(c_src=cam):
                self._commit_current_page()
                dup_mods = copy.deepcopy(c_src.get("modules") or make_default_camera_modules(registry=self.registry))
                src_nm = c_src.get("name") or tr("camera.default_single", "Camera")
                mon_id = str(c_src.get("monitor_id") or active_mid or "")
                grp_id = str(c_src.get("group_id") or "")
                dup_cam = make_camera_entry(
                    name=tr("ui.settings.cams.copy_suffix", "{name} (copy)", name=src_nm),
                    main_source=c_src.get("main_source", ""),
                    sub_source=c_src.get("sub_source", ""),
                    enabled=c_src.get("enabled", True),
                    modules=dup_mods,
                    registry=self.registry,
                    group_id=grp_id,
                )
                if mon_id:
                    dup_cam["monitor_id"] = mon_id
                dup_cam["tree_order"] = self._next_tree_order(grp_id, mon_id)
                self.draft.setdefault("cameras", []).append(dup_cam)
                self._sync_cameras_order_from_tree()
                self._rebuild_nav_tree(select_id=self._current_node_id or "cameras_root", preserve_scroll=True)

            tk.Button(actions, text=tr("ui.settings.cams.btn_dup", "📋 Duplicate"), command=_dup, bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 8))
            tk.Label(
                actions,
                text=tr("ui.settings.cams.drag_order_hint", "To reorder cameras, drag with the mouse in the list"),
                fg="#767c90", bg="#1c1e2a", font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))
            tk.Button(actions, text=tr("ui.settings.cams.btn_del", "🗑 Delete"), command=lambda u=uid: self._delete_camera(u), bg="#44252a", fg="#ff7777", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2").pack(side=tk.RIGHT)
            tk.Button(actions, text=tr("ui.settings.cams.btn_rename", "✏ Rename"), command=lambda u=uid: self._rename_camera(u), bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2").pack(side=tk.RIGHT, padx=(0, 6))

    def _select_nav_node(self, node_id: str):
        if self.nav_tree.exists(node_id):
            self.nav_tree.selection_set(node_id)
            self.nav_tree.focus(node_id)
            self.nav_tree.see(node_id)

    # ------------------------------------------------------------------
    # Сторінка 7: Налаштування конкретної камери + динамічні модулі
    # ------------------------------------------------------------------
    def _build_page_single_camera(self, parent, cam_uuid: str):
        cam = None
        for c in self.draft.get("cameras") or []:
            if c.get("uuid") == cam_uuid:
                cam = c
                break
        if cam is None:
            tk.Label(parent, text=tr("ui.settings.cam.not_found", "Camera not found."), fg="#ff5555", bg="#161720").pack()
            return

        is_op_mode = self._is_draft_operator_mode()
        cam_arch_dir = os.path.join(self._get_effective_archive_root(), "cameras", cam_uuid)
        sub_txt = (
            tr(
                "ui.settings.cam.arch_op",
                "Camera archive folder (disk writes disabled in Operator Mode): {dir}",
                dir=cam_arch_dir,
            )
            if is_op_mode
            else tr("ui.settings.cam.arch_srv", "Camera archive folder: {dir}", dir=cam_arch_dir)
        )
        cam_title_name = cam.get("name") or tr("camera.default_single", "Camera")
        self._section_header(
            parent,
            tr("ui.settings.cam.title", "📹 Camera: {name}", name=cam_title_name),
            sub_txt,
        )

        # Картка 1: Потоки та ідентифікація камери
        src_card = self._make_card(parent, tr("ui.settings.cam.card_src", "Connection & Streams"))
        src_bg = str(src_card.cget("bg"))

        uid_var = tk.StringVar(value=str(cam["uuid"]))
        name_var = tk.StringVar(value=str(cam.get("name", "")))
        en_var = tk.BooleanVar(value=bool(cam.get("enabled", True)))
        main_var = tk.StringVar(value=str(cam.get("main_source", "")))
        sub_var = tk.StringVar(value=str(cam.get("sub_source", "")))

        mod_entries = self.registry.list_modules() if self.registry is not None else []
        mods = cam.setdefault("modules", make_default_camera_modules(registry=self.registry))
        mod_vars = {}
        for ent in mod_entries:
            mid = ent["id"]
            spec = ent["spec"]
            def_cfg = self.registry.get_default_module_config(mid)
            msec = mods.setdefault(mid, {})
            for k, v in def_cfg.items():
                msec.setdefault(k, copy.deepcopy(v))
            mod_vars[mid] = tk.BooleanVar(value=bool(msec.get("on", spec.get("default_enabled", True))))

        test_res_lbl = tk.Label(src_card, text="", fg="#9ba3b8", bg=src_bg, font=("Segoe UI", 8), anchor=tk.W)

        def _commit_cam_base():
            cam["name"] = name_var.get().strip() or tr("camera.default_single", "Camera")
            cam["enabled"] = bool(en_var.get())
            cam["main_source"] = main_var.get().strip()
            cam["sub_source"] = sub_var.get().strip()
            for m_key, m_var in mod_vars.items():
                mods.setdefault(m_key, {})["on"] = bool(m_var.get())
            if self.nav_tree.exists(f"cam:{cam_uuid}"):
                p_icon = "●" if cam["enabled"] else "⏸"
                suf = "" if cam["enabled"] else tr("ui.settings.nav.cam_disabled_suf", " (disabled)")
                self.nav_tree.item(f"cam:{cam_uuid}", text=f"  {p_icon} {cam['name']}{suf}")

        self._page_committers.append(_commit_cam_base)
        base_committer_count = len(self._page_committers)

        name_var.trace_add("write", lambda *_: _commit_cam_base())
        main_var.trace_add("write", lambda *_: _commit_cam_base())
        sub_var.trace_add("write", lambda *_: _commit_cam_base())

        def _w_uuid(box, bg):
            e = tk.Entry(box, textvariable=uid_var, state="readonly", readonlybackground="#20222e", fg="#00e5ff", relief=tk.FLAT, font=("Consolas", 9))
            e.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))

            def _copy_uid():
                try:
                    self.win.clipboard_clear()
                    self.win.clipboard_append(uid_var.get())
                    self._set_footer_status(
                        tr("ui.settings.cam.uuid_copied", "UUID {uuid} copied.", uuid=uid_var.get()),
                        fg="#00e5ff",
                    )
                except Exception:
                    pass

            tk.Button(box, text=tr("ui.settings.cam.btn_copy", "📋 Copy"), command=_copy_uid, bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2").pack(side=tk.LEFT)
            return e

        self._add_row(src_card, tr("ui.settings.cam.uuid_label", "Camera UUID:"), "camera.uuid", _w_uuid)

        def _w_name(box, bg):
            e = tk.Entry(box, textvariable=name_var, bg="#252836", fg="#ffffff", insertbackground="white", relief=tk.FLAT, font=("Segoe UI", 9))
            e.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 8))
            tk.Checkbutton(box, text=tr("ui.settings.cam.enabled_chk", "Camera enabled"), variable=en_var, command=_commit_cam_base, bg=bg, fg="#75e08b", selectcolor="#252836", activebackground=bg, activeforeground="#75e08b", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
            return e

        self._add_row(src_card, tr("ui.settings.cam.name_label", "Name / description:"), "camera.name", _w_name)

        def _run_stream_test(kind_label, raw_src):
            src_val = raw_src.strip()
            test_res_lbl.configure(
                text=tr("ui.settings.cam.testing_stream", "Testing '{kind}' ({src})...", kind=kind_label, src=src_val),
                fg="#ffcc00",
            )
            dec_mode = str(self.draft.get("hardware", {}).get("video_decode_mode", "cpu"))

            def _t():
                ok, msg = probe_stream_info(src_val, decode_mode=dec_mode)
                self._safe_set_label(test_res_lbl, f"[{kind_label}] {msg}", "#75e08b" if ok else "#ff5555")

            threading.Thread(target=_t, daemon=True).start()

        def _w_source(var, kind_lbl):
            def _fn(box, bg):
                e = tk.Entry(box, textvariable=var, bg="#252836", fg="#ffffff", insertbackground="white", relief=tk.FLAT, font=("Segoe UI", 9))
                e.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 4))

                def _browse_file():
                    fp = filedialog.askopenfilename(
                        parent=self.win,
                        title=tr("ui.settings.cam.pick_video_title", "Select video file ({kind})", kind=kind_lbl),
                        filetypes=[
                            (tr("ui.settings.cam.ft_video", "Video files"), "*.mp4 *.avi *.mkv *.mov *.ts"),
                            (tr("ui.settings.cam.ft_all", "All files"), "*.*"),
                        ],
                    )
                    if fp:
                        var.set(os.path.normpath(fp))
                        _commit_cam_base()

                tk.Button(box, text="📁", command=_browse_file, bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), width=3, pady=4, cursor="hand2").pack(side=tk.LEFT, padx=(0, 4))
                tk.Button(box, text=tr("ui.settings.cam.btn_test", "▶ Test"), command=lambda: _run_stream_test(kind_lbl, var.get()), bg="#233b56", fg="#00e5ff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2").pack(side=tk.LEFT)
                return e
            return _fn

        self._add_row(src_card, tr("ui.settings.cam.main_label", "Main stream (Main):"), "camera.main_source", _w_source(main_var, "Main"))
        self._add_row(src_card, tr("ui.settings.cam.sub_label", "Sub-stream (Grid Sub):"), "camera.sub_source", _w_source(sub_var, "Sub"))
        test_res_lbl.pack(fill=tk.X, pady=(4, 0))

        # Картка 2: ОДНА ПАНЕЛЬ З ЧЕКБОКСАМИ МОДУЛІВ В РЯДОК (динамічно з ModuleRegistry)
        mod_bar = self._make_card(parent, tr("ui.settings.cam.card_mods", "Analytics & Recording Modules for This Camera"))
        m_bg = str(mod_bar.cget("bg"))
        chk_container = tk.Frame(mod_bar, bg=m_bg)
        chk_container.pack(fill=tk.X, pady=(0, 4))

        inline_mods_holder = tk.Frame(parent, bg="#161720")
        inline_mods_holder.pack(fill=tk.X)

        def _rebuild_inline_module_blocks():
            for fn in list(self._page_committers[base_committer_count:]):
                try:
                    fn()
                except Exception:
                    pass
            self._page_committers = self._page_committers[:base_committer_count]
            _commit_cam_base()

            for ch in list(inline_mods_holder.winfo_children()):
                ch.destroy()

            for ent in mod_entries:
                mid = ent["id"]
                if mod_vars[mid].get():
                    self._build_dynamic_module_card(inline_mods_holder, ent["spec"], mods.setdefault(mid, {}))

        if not mod_entries:
            tk.Label(
                chk_container,
                text=tr("ui.settings.cam.no_mods", "No modules found in scripts/modules/."),
                fg="#888c9e",
                bg=m_bg,
                font=("Segoe UI", 9),
            ).pack(anchor=tk.W)
        else:
            per_row = 4
            has_disk_mods = False
            for r_idx in range(0, len(mod_entries), per_row):
                row_fr = tk.Frame(chk_container, bg=m_bg)
                row_fr.pack(fill=tk.X, pady=2)
                for ent in mod_entries[r_idx:r_idx + per_row]:
                    mid = ent["id"]
                    spec = ent["spec"]
                    is_rec_mod = (spec.get("kind") == "recorder" or bool(spec.get("writes_to_disk")))
                    if is_rec_mod:
                        has_disk_mods = True
                    lock_mod_toggle = bool(is_op_mode and is_rec_mod)
                    mod_disp_name = tr(f"mod.{mid}.name", spec.get("name", mid))
                    m_label = f"{spec.get('icon', '🧩')} {mod_disp_name}"
                    grp = tk.Frame(row_fr, bg="#252836", padx=8, pady=5)
                    grp.pack(side=tk.LEFT, padx=(0, 10))
                    tk.Checkbutton(
                        grp,
                        text=f"{m_label} 🔒" if lock_mod_toggle else m_label,
                        variable=mod_vars[mid],
                        command=_rebuild_inline_module_blocks,
                        state=tk.DISABLED if lock_mod_toggle else tk.NORMAL,
                        bg="#252836",
                        fg="#8d95ab" if lock_mod_toggle else "#ffffff",
                        disabledforeground="#7d849c",
                        selectcolor="#151720",
                        activebackground="#252836",
                        activeforeground="#00e5ff",
                        font=("Segoe UI", 9, "bold"),
                        cursor="arrow" if lock_mod_toggle else "hand2",
                    ).pack(side=tk.LEFT)
                    HelpButton(
                        grp,
                        help_text=ConfigManager.get_help_text(f"{mid}.on", registry=self.registry),
                        title=m_label,
                        bg="#252836",
                    ).pack(side=tk.LEFT, padx=(4, 0))
            if is_op_mode and has_disk_mods:
                op_mod_note = tk.Label(
                    mod_bar,
                    text=tr(
                        "ui.settings.cam.op_mod_note",
                        "👤 Operator Mode: disk-writing modules are temporarily disabled at runtime and locked without losing saved settings.",
                    ),
                    fg="#ffcc00",
                    bg="#2c2416",
                    font=("Segoe UI", 8, "bold"),
                    padx=10,
                    pady=5,
                    anchor=tk.W,
                    justify=tk.LEFT,
                    wraplength=700,
                )
                op_mod_note.pack(fill=tk.X, pady=(4, 2))
                self._bind_auto_wrap(op_mod_note, initial=700, min_wrap=220, pad=20)

        tools_row = tk.Frame(mod_bar, bg=m_bg)
        tools_row.pack(fill=tk.X, pady=(6, 0))

        def _copy_modules_to_others():
            self._commit_current_page()
            others = [c for c in (self.draft.get("cameras") or []) if c.get("uuid") != cam_uuid]
            if not others:
                messagebox.showinfo(
                    tr("ui.settings.cam.copy_title", "Copy Modules"),
                    tr("ui.settings.cam.copy_no_others", "No other cameras available to copy to."),
                    parent=self.win,
                )
                return
            _open_copy_modules_modal(
                self.win, cam, others,
                on_done=lambda n: self._set_footer_status(
                    tr(
                        "ui.settings.cam.copy_done",
                        "Module settings copied to {n} camera(s) (click 'Apply').",
                        n=n,
                    ),
                    fg="#00e5ff",
                ),
            )

        def _apply_to_all_cameras():
            self._commit_current_page()
            others = [c for c in (self.draft.get("cameras") or []) if c.get("uuid") != cam_uuid]
            if not others:
                messagebox.showinfo(
                    tr("ui.settings.cam.btn_apply_all_cams", "Apply to all cameras"),
                    tr("ui.settings.cam.copy_no_others", "No other cameras available to copy to."),
                    parent=self.win,
                )
                return

            cam_gid = str(cam.get("group_id") or "")
            cam_mid = str(cam.get("monitor_id") or "")
            branch_others = []
            if cam_gid:
                groups = self.draft.get("camera_groups") or []
                children_map = {}
                for g in groups:
                    if isinstance(g, dict) and g.get("id"):
                        children_map.setdefault(str(g.get("parent_id") or ""), []).append(str(g["id"]))
                target_gids = set()
                stack = [cam_gid]
                while stack:
                    cur = stack.pop()
                    if cur in target_gids:
                        continue
                    target_gids.add(cur)
                    stack.extend(children_map.get(cur, []))
                branch_others = [c for c in others if str(c.get("group_id") or "") in target_gids]

            mon_others = [c for c in others if cam_mid and str(c.get("monitor_id") or "") == cam_mid]

            targets = others
            if branch_others or (len(self.draft.get("camera_monitors") or []) > 1 and mon_others):
                choice = {"val": None}
                dlg = tk.Toplevel(self.win)
                dlg.title(tr("ui.settings.cam.btn_apply_all_cams", "Apply to all cameras"))
                dlg.configure(bg="#181818")
                dlg.resizable(False, False)
                dlg.transient(self.win)
                dlg.grab_set()
                try:
                    px, py = self.win.winfo_pointerxy()
                    dlg.geometry(format_pos_str(px - 120, py + 12))
                except Exception:
                    pass
                frm = tk.Frame(dlg, bg="#181818", padx=18, pady=16)
                frm.pack(fill=tk.BOTH, expand=True)
                tk.Label(
                    frm,
                    text=tr(
                        "ui.settings.cam.apply_scope_prompt",
                        "Apply current camera settings to:",
                    ),
                    bg="#181818", fg="#f3f3f3", font=("Segoe UI", 10, "bold"), anchor="w",
                ).pack(fill=tk.X, pady=(0, 12))

                btns = tk.Frame(frm, bg="#181818")
                btns.pack(fill=tk.X)

                def _pick(val):
                    choice["val"] = val
                    dlg.destroy()

                if branch_others:
                    tk.Button(
                        btns,
                        text=tr("ui.settings.cam.apply_scope_branch", "All in current branch ({n})", n=len(branch_others)),
                        command=lambda: _pick("branch"),
                        bg="#1f4d36", fg="#75e08b", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2",
                    ).pack(side=tk.LEFT, padx=(0, 8))
                if len(self.draft.get("camera_monitors") or []) > 1 and mon_others:
                    tk.Button(
                        btns,
                        text=tr("ui.settings.cam.apply_scope_monitor", "All in current monitor ({n})", n=len(mon_others)),
                        command=lambda: _pick("monitor"),
                        bg="#2f3346", fg="#00e5ff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2",
                    ).pack(side=tk.LEFT, padx=(0, 8))
                tk.Button(
                    btns,
                    text=tr("ui.settings.cam.apply_scope_all", "All cameras ({n})", n=len(others)),
                    command=lambda: _pick("all"),
                    bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2",
                ).pack(side=tk.LEFT, padx=(0, 8))
                tk.Button(
                    btns,
                    text=tr("ui.common.cancel", "Cancel"),
                    command=lambda: _pick(None),
                    bg="#2d2d2d", fg="#e5e5e5", relief=tk.FLAT, font=("Segoe UI", 9), padx=12, pady=6, cursor="hand2",
                ).pack(side=tk.LEFT)

                dlg.bind("<Escape>", lambda _e: _pick(None))
                dlg.protocol("WM_DELETE_WINDOW", lambda: _pick(None))
                self.win.wait_window(dlg)
                if choice["val"] is None:
                    return
                if choice["val"] == "branch":
                    targets = branch_others
                elif choice["val"] == "monitor":
                    targets = mon_others

            src_mods = copy.deepcopy(cam.get("modules") or mods)
            for tc in targets:
                tc["modules"] = copy.deepcopy(src_mods)
            self._set_footer_status(
                tr(
                    "ui.settings.cam.apply_all_done",
                    "Current camera settings applied to {n} camera(s) (click 'Apply').",
                    n=len(targets),
                ),
                fg="#75e08b",
            )

        def _save_as_template():
            self._commit_current_page()
            self.draft["default_camera_modules"] = copy.deepcopy(mods)
            self._set_footer_status(
                tr("ui.settings.cam.tpl_saved", "Module configuration saved as template for new cameras."),
                fg="#75e08b",
            )

        tk.Button(
            tools_row, text=tr("ui.settings.cam.btn_apply_all_cams", "✨ Apply to all cameras"),
            command=_apply_to_all_cameras, bg="#1f4d36", fg="#75e08b",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2"
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            tools_row, text=tr("ui.settings.cam.btn_copy_mods", "📋 Copy module settings to other cameras..."),
            command=_copy_modules_to_others, bg="#2f3346", fg="#00e5ff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2"
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            tools_row, text=tr("ui.settings.cam.btn_save_tpl", "💾 Save as template for new cameras"),
            command=_save_as_template, bg="#2f3346", fg="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2"
        ).pack(side=tk.LEFT)

        _rebuild_inline_module_blocks()

    # ------------------------------------------------------------------
    # Декларативний рендерер картки модуля з MODULE_SPEC['settings_schema']
    # ------------------------------------------------------------------
    def _build_dynamic_module_card(self, parent, spec: dict, sec: dict):
        mid = str(spec.get("id", "module"))
        mod_name = tr(f"mod.{mid}.name", spec.get("name", mid))
        title = tr(
            "ui.settings.mod_card.title",
            "{icon} Settings: {name}",
            icon=spec.get("icon", "🧩"),
            name=mod_name,
        )
        raw_subtitle = str(spec.get("description") or "").strip()
        subtitle = tr(f"mod.{mid}.description", raw_subtitle) if raw_subtitle else ""
        card = self._make_card(parent, title, subtitle=subtitle)

        schema = spec.get("settings_schema") or []
        if not schema:
            tk.Label(
                card,
                text=tr("ui.settings.mod_card.no_params", "This module has no additional parameters."),
                fg="#8d95ab",
                bg=str(card.cget("bg")),
                font=("Segoe UI", 8),
            ).pack(anchor=tk.W)
            return

        is_op_mode = self._is_draft_operator_mode()
        is_recorder_card = (spec.get("kind") == "recorder" or bool(spec.get("writes_to_disk")))
        has_disk_fields = any(bool(fld.get("disk_write")) for fld in schema)

        if is_op_mode and is_recorder_card:
            rec_lock_lbl = tk.Label(
                card,
                text=tr(
                    "ui.settings.mod_card.op_rec_locked",
                    "🔒 Operator Mode: disk recording is disabled. Parameters are locked, but saved settings remain preserved.",
                ),
                fg="#ffcc00",
                bg="#2c2416",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=6,
                anchor=tk.W,
                justify=tk.LEFT,
                wraplength=700,
            )
            rec_lock_lbl.pack(fill=tk.X, pady=(0, 8))
            self._bind_auto_wrap(rec_lock_lbl, initial=700, min_wrap=220, pad=20)
        elif is_op_mode and has_disk_fields:
            ai_lock_lbl = tk.Label(
                card,
                text=tr(
                    "ui.settings.mod_card.op_ai_disk_locked",
                    "👤 Operator Mode: live detection and overlays remain active, while saving files and auto-cleanup on disk are disabled (corresponding fields are locked without losing values).",
                ),
                fg="#ffcc00",
                bg="#2c2416",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=6,
                anchor=tk.W,
                justify=tk.LEFT,
                wraplength=700,
            )
            ai_lock_lbl.pack(fill=tk.X, pady=(0, 8))
            self._bind_auto_wrap(ai_lock_lbl, initial=700, min_wrap=220, pad=20)

        raw_vars = {}
        choices_cache = {}
        conditional_bindings = []  # list of (widgets_list, disable_when_dict)
        operator_locked_widgets = []
        rows_by_key = {}
        notice_items = []

        building_card = True

        def _current_values_dict() -> dict:
            vals = {}
            for fld in schema:
                k = fld.get("key")
                if not k or k not in raw_vars:
                    continue
                ftype = str(fld.get("type", "string")).lower()
                if ftype == "bool":
                    vals[k] = bool(raw_vars[k].get())
                elif ftype == "int":
                    vals[k] = _clamp_int(raw_vars[k].get(), fld.get("default", 0), fld.get("min", -10**9), fld.get("max", 10**9))
                elif ftype == "float":
                    vals[k] = _clamp_float(raw_vars[k].get(), fld.get("default", 0.0), fld.get("min", -1e9), fld.get("max", 1e9))
                elif ftype == "choice":
                    choices = choices_cache.get(k) or []
                    dflt = fld.get("default", choices[0][0] if choices else "")
                    vals[k] = self._choice_key_from(choices, raw_vars[k].get(), dflt)
                elif ftype == "date_range":
                    vals[k] = raw_vars[k].get().strip()
                    k_to = fld.get("key_to")
                    if k_to and k_to in raw_vars:
                        vals[k_to] = raw_vars[k_to].get().strip()
                else:
                    vals[k] = raw_vars[k].get().strip()
            return vals

        def _commit():
            if building_card:
                return
            vals = _current_values_dict()
            for k, v in vals.items():
                sec[k] = v

        def _sync_dynamic_states(*_):
            if building_card:
                return
            vals = _current_values_dict()
            for widgets, cond in conditional_bindings:
                is_disabled = _matches_condition(cond, vals)
                for w in widgets:
                    try:
                        if isinstance(w, ttk.Combobox):
                            w.configure(state=tk.DISABLED if is_disabled else "readonly")
                        else:
                            w.configure(state=tk.DISABLED if is_disabled else tk.NORMAL)
                    except Exception:
                        pass

            for w in operator_locked_widgets:
                try:
                    w.configure(state=tk.DISABLED)
                except Exception:
                    pass

            for n_info in notice_items:
                n_lbl = n_info["label"]
                after_row = rows_by_key.get(n_info["after_key"])
                active = _matches_condition(n_info["when"], vals)
                try:
                    if active:
                        if str(n_lbl.winfo_manager()) != "pack":
                            if after_row is not None:
                                n_lbl.pack(fill=tk.X, pady=(4, 6), after=after_row)
                            else:
                                n_lbl.pack(fill=tk.X, pady=(4, 6))
                    else:
                        n_lbl.pack_forget()
                except Exception:
                    pass
            _commit()

        self._page_committers.append(_commit)

        for fld in schema:
            key = fld.get("key")
            if not key:
                continue
            ftype = str(fld.get("type", "string")).lower()
            raw_label = str(fld.get("label") or f"{key}:")
            label = tr(f"mod.{mid}.field.{key}.label", raw_label)
            raw_help = str(fld.get("help") or "")
            help_text = tr(f"mod.{mid}.field.{key}.help", raw_help) if raw_help else ""
            disable_cond = fld.get("disable_when")

            created_widgets = []

            if ftype == "bool":
                var = tk.BooleanVar(value=bool(sec.get(key, fld.get("default", False))))
                raw_vars[key] = var
                raw_bt = str(fld.get("bool_text") or "")
                bool_txt = tr(f"mod.{mid}.field.{key}.bool_text", raw_bt) if raw_bt else ""

                def _fn_bool(box, bg_c, v=var, bt=bool_txt):
                    cb = tk.Checkbutton(
                        box, text=bt, variable=v, command=_sync_dynamic_states,
                        bg=bg_c, fg="#ffffff", selectcolor="#252836",
                        activebackground=bg_c, activeforeground="#ffffff", font=("Segoe UI", 9),
                    )
                    cb.pack(side=tk.LEFT)
                    created_widgets.append(cb)
                    return cb

                row, _ = self._add_row(card, label, f"{mid}.{key}", _fn_bool, help_text=help_text)

            elif ftype in ("int", "float"):
                dflt = fld.get("default", 0 if ftype == "int" else 0.0)
                min_v = fld.get("min", 0)
                max_v = fld.get("max", 10000)
                step_v = fld.get("step", 1)
                var = tk.StringVar(value=str(sec.get(key, dflt)))
                raw_vars[key] = var
                var.trace_add("write", lambda *_: _commit())

                def _fn_num(box, bg_c, v=var, fr=min_v, to_=max_v, inc=step_v):
                    sp = tk.Spinbox(
                        box, from_=fr, to=to_, increment=inc, textvariable=v, width=12,
                        bg="#252836", fg="#ffffff",
                        disabledbackground="#1a1c26", disabledforeground="#7d8499",
                        buttonbackground="#2f3346", relief=tk.FLAT,
                        font=("Segoe UI", 9), command=_sync_dynamic_states,
                    )
                    sp.pack(side=tk.LEFT)
                    created_widgets.append(sp)
                    return sp

                row, _ = self._add_row(card, label, f"{mid}.{key}", _fn_num, help_text=help_text)

            elif ftype == "choice":
                prov_fn = fld.get("choices_provider")
                if callable(prov_fn):
                    try:
                        choices = list(prov_fn() or [])
                    except Exception:
                        choices = []
                else:
                    choices = list(fld.get("choices") or [])
                if not choices:
                    cur_d = str(sec.get(key, fld.get("default", "")))
                    choices = [(cur_d, cur_d)]

                choices_cache[key] = choices
                cur_val = str(sec.get(key, fld.get("default", choices[0][0])))
                # Якщо збережений ключ наразі відсутній у динамічному каталозі, не губимо його
                if cur_val and all(str(ck).lower() != cur_val.lower() for ck, _ in choices):
                    choices.append((cur_val, cur_val))

                var = tk.StringVar(value=self._choice_label_for(choices, cur_val))
                raw_vars[key] = var

                def _fn_choice(box, bg_c, v=var, ch=choices):
                    cb = ttk.Combobox(
                        box, textvariable=v, values=[lbl for _, lbl in ch],
                        state="readonly", width=52,
                        style="SettingsDark.TCombobox",
                    )
                    cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
                    style_dark_combobox_popdown(cb)
                    cb.bind("<<ComboboxSelected>>", _sync_dynamic_states)
                    created_widgets.append(cb)
                    return cb

                row, _ = self._add_row(card, label, f"{mid}.{key}", _fn_choice, help_text=help_text)

            elif ftype == "date_range":
                key_to = str(fld.get("key_to") or "date_to")
                v1 = tk.StringVar(value=str(sec.get(key, fld.get("default", ""))))
                v2 = tk.StringVar(value=str(sec.get(key_to, fld.get("default_to", ""))))
                raw_vars[key] = v1
                raw_vars[key_to] = v2
                v1.trace_add("write", lambda *_: _commit())
                v2.trace_add("write", lambda *_: _commit())

                def _fn_dates(box, bg_c, var1=v1, var2=v2):
                    tk.Label(box, text=tr("ui.settings.mod_card.date_from", "From:"), fg="#9ba3b8", bg=bg_c, font=("Segoe UI", 8)).pack(side=tk.LEFT)
                    e1 = tk.Entry(box, textvariable=var1, width=12, bg="#252836", fg="#ffffff", disabledbackground="#1a1c26", disabledforeground="#7d8499", insertbackground="white", relief=tk.FLAT, font=("Consolas", 9))
                    e1.pack(side=tk.LEFT, ipady=3, padx=(4, 10))
                    tk.Label(box, text=tr("ui.settings.mod_card.date_to", "To:"), fg="#9ba3b8", bg=bg_c, font=("Segoe UI", 8)).pack(side=tk.LEFT)
                    e2 = tk.Entry(box, textvariable=var2, width=12, bg="#252836", fg="#ffffff", disabledbackground="#1a1c26", disabledforeground="#7d8499", insertbackground="white", relief=tk.FLAT, font=("Consolas", 9))
                    e2.pack(side=tk.LEFT, ipady=3, padx=(4, 8))
                    tk.Label(box, text=tr("ui.settings.mod_card.date_hint", "(YYYY-MM-DD or empty)"), fg="#767c90", bg=bg_c, font=("Segoe UI", 8)).pack(side=tk.LEFT)
                    created_widgets.extend([e1, e2])
                    return box

                row, _ = self._add_row(card, label, f"{mid}.{key}", _fn_dates, help_text=help_text)

            else:
                var = tk.StringVar(value=str(sec.get(key, fld.get("default", ""))))
                raw_vars[key] = var
                var.trace_add("write", lambda *_: _commit())

                def _fn_str(box, bg_c, v=var):
                    e = tk.Entry(box, textvariable=v, bg="#252836", fg="#ffffff", disabledbackground="#1a1c26", disabledforeground="#7d8499", insertbackground="white", relief=tk.FLAT, font=("Segoe UI", 9))
                    e.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=3)
                    created_widgets.append(e)
                    return e

                row, _ = self._add_row(card, label, f"{mid}.{key}", _fn_str, help_text=help_text)

            rows_by_key[key] = row
            if isinstance(disable_cond, dict) and disable_cond and created_widgets:
                conditional_bindings.append((created_widgets, disable_cond))
            if is_op_mode and (is_recorder_card or bool(fld.get("disk_write"))) and created_widgets:
                operator_locked_widgets.extend(created_widgets)

        for n_idx, n_def in enumerate(spec.get("notices") or []):
            if not isinstance(n_def, dict) or not n_def.get("text"):
                continue
            n_lbl = tk.Label(
                card,
                text=tr(f"mod.{mid}.notice.{n_idx}", str(n_def["text"])),
                fg=str(n_def.get("fg") or "#00e5ff"),
                bg=str(n_def.get("bg") or "#1b2c3b"),
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=6,
                justify=tk.LEFT,
                wraplength=720,
                anchor=tk.W,
            )
            notice_items.append({
                "label": n_lbl,
                "after_key": str(n_def.get("after_key") or ""),
                "when": n_def.get("when") or {},
            })

        building_card = False
        _sync_dynamic_states()

    @staticmethod
    def _choice_label_for(choices, key: str) -> str:
        k = str(key or "").strip().lower()
        for ck, lbl in choices:
            if str(ck).strip().lower() == k:
                return lbl
        return choices[0][1] if choices else str(key)

    @staticmethod
    def _choice_key_from(choices, label: str, default: str) -> str:
        for ck, lbl in choices:
            if lbl == label or str(ck) == str(label):
                return ck
        return default



def _open_copy_modules_modal(parent, src_cam: dict, target_cams: list, on_done=None):
    dlg = tk.Toplevel(parent)
    dlg.title(tr("ui.settings.copy_modal.title", "Copy Modules"))
    dlg.configure(bg="#1c1e2a")
    dlg.transient(parent)
    dlg.grab_set()

    def_cam_nm = tr("camera.default_single", "Camera")
    src_name = src_cam.get("name") or def_cam_nm
    tk.Label(
        dlg,
        text=tr(
            "ui.settings.copy_modal.prompt",
            "Copy modules and their settings from '{name}' to:",
            name=src_name,
        ),
        fg="#00e5ff", bg="#1c1e2a", font=("Segoe UI", 10, "bold"), padx=14, pady=12, anchor=tk.W
    ).pack(fill=tk.X)

    list_h = min(360, max(100, len(target_cams) * 28 + 12))
    scroll_box = ScrollableFrame(dlg, bg="#1c1e2a")
    scroll_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 4))
    scroll_box.canvas.configure(height=list_h, width=420)

    vars_map = []
    for c in target_cams:
        v = tk.BooleanVar(value=True)
        vars_map.append((c, v))
        c_nm = c.get("name") or def_cam_nm
        tk.Checkbutton(
            scroll_box.inner,
            text=f"{c_nm}  ({c.get('main_source') or c['uuid'][:8]})",
            variable=v, bg="#1c1e2a", fg="#ffffff", selectcolor="#252836",
            activebackground="#1c1e2a", activeforeground="#ffffff", font=("Segoe UI", 9), anchor=tk.W
        ).pack(fill=tk.X, padx=4, pady=2)

    btns = tk.Frame(dlg, bg="#1c1e2a", padx=14, pady=12)
    btns.pack(fill=tk.X)

    def _apply():
        cnt = 0
        src_mods = src_cam.get("modules") or {}
        for tc, v in vars_map:
            if v.get():
                tc["modules"] = copy.deepcopy(src_mods)
                cnt += 1
        dlg.destroy()
        if on_done and cnt > 0:
            on_done(cnt)

    tk.Button(btns, text=tr("ui.common.cancel", "Cancel"), command=dlg.destroy, bg="#353849", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=4).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(btns, text=tr("ui.settings.copy_modal.btn_copy", "Copy"), command=_apply, bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"), padx=12, pady=4).pack(side=tk.RIGHT)

    parent.update_idletasks()
    dlg.update_idletasks()
    px = parent.winfo_rootx() + max(0, (parent.winfo_width() - max(420, dlg.winfo_reqwidth())) // 2)
    py = parent.winfo_rooty() + max(0, (parent.winfo_height() - max(220, dlg.winfo_reqheight())) // 2)
    dlg.geometry(format_pos_str(px, py))
    dlg.wait_window()
