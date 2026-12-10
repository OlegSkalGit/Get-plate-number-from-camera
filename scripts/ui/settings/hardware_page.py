import os
import re
import sys
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox

from scripts.core.i18n import tr
from scripts.core.hardware_info import (
    get_installed_ort_package,
    check_cuda_libraries_status,
    download_cuda_libraries,
    prepare_cuda_dll_environment,
    get_cuda_dir,
    assess_ai_modes,
    ensure_ai_backend_dependencies,
)
from scripts.ui.helpers import (
    HelpButton,
    bind_single_line_ellipsis,
    set_single_line_ellipsis_text,
    bind_hover_tooltip,
    style_dark_combobox_popdown,
)
from scripts.ui.settings.common import (
    _get_ai_backend_choices,
    _get_hw_decode_choices,
    _get_resize_choices,
    _clamp_int,
    _clamp_float,
)


class HardwarePageMixin:
    def _build_page_hardware(self, parent):
        self._section_header(
            parent,
            tr("ui.settings.hw.title", "⚡ Hardware, Resources & GPU Acceleration"),
            tr(
                "ui.settings.hw.subtitle",
                "Live CPU/RAM/GPU/disk telemetry, support checks for CUDA/DirectML/OpenVINO/NVENC/copy, and performance settings.",
            ),
        )
        hw = self.draft.setdefault("hardware", {})

        setup_card = self._make_card(
            parent,
            tr("ui.settings.hw.autosetup_card", "Full System Auto-Setup (1 click)"),
            tr(
                "ui.settings.hw.autosetup_desc",
                "Checks the PC, missing Python packages, optimal ONNX Runtime (CUDA / DirectML / CPU), CUDA/cuDNN libraries in cuda/, all module models/resources, and optimal hardware & camera settings — with a preview confirmation plan, progress bar, and instant apply.",
            ),
            bg="#17242c",
        )
        setup_bg = str(setup_card.cget("bg"))
        setup_bar = tk.Frame(setup_card, bg=setup_bg)
        setup_bar.pack(fill=tk.X)

        tk.Button(
            setup_bar,
            text=tr("ui.settings.hw.autosetup_btn", "🚀 Full Auto-Setup (1 click)"),
            command=self._open_full_autosetup_dialog,
            bg="#1565c0",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        HelpButton(
            setup_bar,
            title=tr("ui.settings.hw.autosetup_card", "Full System Auto-Setup (1 click)"),
            help_text=tr(
                "ui.settings.hw.autosetup_help",
                "Opens the automatic setup wizard with a plan preview and confirmation:\n1) Checks and installs missing Python dependencies (.venv);\n2) Selects and installs optimal ONNX Runtime (NVIDIA CUDA → DirectML → CPU);\n3) Checks and downloads missing CUDA / cuDNN DLLs into ./cuda/;\n4) Checks and downloads models/resources for all active modules;\n5) Tunes optimal hardware, decoding, and camera codec parameters, saves config.json and applies immediately (or prompts restart if older native .dll/.pyd files are already loaded in memory).",
            ),
            bg=setup_bg,
        ).pack(side=tk.LEFT)

        tel_card = self._make_card(parent, tr("ui.settings.hw.tel_card", "Hardware resources of this PC (live updates)"))
        tel_bg = str(tel_card.cget("bg"))

        hw_tiles_wrap = tk.Frame(tel_card, bg=tel_bg)
        hw_tiles_wrap.pack(fill=tk.X, pady=(0, 8))

        sys_bg = "#181a24"
        sys_frame, sys_inner, sys_title_lbl, sys_meta_lbl = self._create_hw_group_frame(
            hw_tiles_wrap,
            border_col="#2b6b88",
            title_txt=tr("ui.settings.hw.sys_title", "🖥 System"),
            title_col="#80e5ff",
            meta_txt=tr("ui.settings.hw.sys_meta", "Processor and memory"),
            bg=sys_bg,
            init_px=300,
        )

        loading_txt = tr("ui.common.loading", "Loading...")
        cpu_tile, cpu_inner, cpu_tbg, cpu_title_lbl, cpu_sub_lbl = self._create_hw_tile_frame(
            sys_inner, "#00e5ff", tr("ui.settings.hw.cpu_title", "Processor (CPU)"), "#9ee8ff"
        )
        lbl_cpu = tk.Label(
            cpu_inner,
            text=loading_txt,
            fg="#d5dae8",
            bg=cpu_tbg,
            font=("Segoe UI", 8),
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=200,
        )
        lbl_cpu.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        self._bind_auto_wrap(lbl_cpu, initial=200, min_wrap=105, pad=4)
        pb_cpu = ttk.Progressbar(cpu_inner, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
        pb_cpu.pack(side=tk.BOTTOM, fill=tk.X)

        ram_tile, ram_inner, ram_tbg, ram_title_lbl, ram_sub_lbl = self._create_hw_tile_frame(
            sys_inner, "#75e08b", tr("ui.settings.hw.ram_title", "Memory (RAM)"), "#75e08b"
        )
        lbl_ram = tk.Label(
            ram_inner,
            text=loading_txt,
            fg="#d5dae8",
            bg=ram_tbg,
            font=("Segoe UI", 8),
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=200,
        )
        lbl_ram.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        self._bind_auto_wrap(lbl_ram, initial=200, min_wrap=105, pad=4)
        pb_ram = ttk.Progressbar(ram_inner, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
        pb_ram.pack(side=tk.BOTTOM, fill=tk.X)

        sys_group = {
            "key": "system",
            "frame": sys_frame,
            "inner_wrap": sys_inner,
            "inner_uniform": "hw_sys_inner",
            "title_lbl": sys_title_lbl,
            "meta_lbl": sys_meta_lbl,
            "tiles": [cpu_tile, ram_tile],
            "prev_in_cols": 0,
            "prev_in_rows": 0,
        }

        disks_frame = tk.Frame(tel_card, bg=tel_bg)
        disks_frame.pack(fill=tk.X, pady=(2, 0))

        self._telemetry_labels = {
            "hw_tiles_wrap": hw_tiles_wrap,
            "gpus_frame": hw_tiles_wrap,
            "sys_group": sys_group,
            "sys_frame": sys_frame,
            "cpu_tile": cpu_tile,
            "ram_tile": ram_tile,
            "cpu_title_lbl": cpu_title_lbl,
            "cpu_sub_lbl": cpu_sub_lbl,
            "cpu_lbl": lbl_cpu,
            "cpu_pb": pb_cpu,
            "ram_title_lbl": ram_title_lbl,
            "ram_sub_lbl": ram_sub_lbl,
            "ram_lbl": lbl_ram,
            "ram_pb": pb_ram,
            "hw_layout_state": {"sig": None, "prev_cols": 0, "prev_rows": 0},
            "gpu_sig": None,
            "gpu_rows": [],
            "gpu_groups": [],
            "disks_frame": disks_frame,
            "disks_mounts": None,
            "disks_sig": None,
            "disk_rows": {},
            "phys_groups": [],
        }
        hw_tiles_wrap.bind("<Configure>", lambda e: self._relayout_hw_tiles(e.width), add="+")
        self._tick_telemetry()

        mode_card = self._make_card(
            parent,
            tr("ui.settings.hw.modes_card", "Neural Network (AI) & Acceleration Modes"),
            tr(
                "ui.settings.hw.modes_desc",
                "Tiles show speed rating (🏆 #1 Fastest → 🐢 Slowest), support level (✔ Full / ⚙ Need pkg / 🚫 Not supported), and short '+ / −' hints. Click any tile to see full pros, cons, and required steps (CUDA auto-installs on selection).",
            ),
        )
        mode_bg = str(mode_card.cget("bg"))

        self._caps_summary_lbl = tk.Label(
            mode_card,
            text=tr("ui.settings.hw.caps_checking", "Checking available AI modes and GPU..."),
            fg="#ffcc00", bg=mode_bg, font=("Segoe UI", 9, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=440
        )
        self._caps_summary_lbl.pack(fill=tk.X, pady=(0, 6))
        self._bind_auto_wrap(self._caps_summary_lbl, initial=440, min_wrap=220)

        self._hw_restart_bar = tk.Frame(
            mode_card, bg="#3b2814", padx=10, pady=7,
            highlightthickness=1, highlightbackground="#ffcc00"
        )

        self._hw_auto_box = tk.Frame(mode_card, bg=mode_bg)
        self._caps_container = tk.Frame(mode_card, bg=mode_bg)
        self._caps_container.pack(fill=tk.X)
        if self._hw_auto_note is not None:
            self._render_hw_auto_box()
        if self._last_caps is not None:
            self._render_caps_matrix(self._last_caps)

        cfg_card = self._make_card(parent, tr("ui.settings.hw.cfg_card", "Processor/Graphics & Display Parameters"))

        ai_choices = _get_ai_backend_choices()
        dec_choices = _get_hw_decode_choices()
        resz_choices = _get_resize_choices()

        ai_var = tk.StringVar(value=self._choice_label_for(ai_choices, str(hw.get("ai_backend", "cpu"))))
        thr_var = tk.StringVar(value=str(hw.get("ai_threads", 2)))
        aifps_var = tk.StringVar(value=str(hw.get("ai_max_fps_per_cam", 8.0)))
        dec_var = tk.StringVar(value=self._choice_label_for(dec_choices, str(hw.get("video_decode_mode", "cpu"))))
        gfps_var = tk.StringVar(value=str(hw.get("display_grid_fps", 12.0)))
        dfps_var = tk.StringVar(value=str(hw.get("display_detail_fps", 25.0)))
        resz_var = tk.StringVar(value=self._choice_label_for(resz_choices, str(hw.get("display_resize_method", "linear"))))
        ocl_var = tk.BooleanVar(value=bool(hw.get("use_opencv_opencl", False)))

        self._hw_widget_vars = {
            "ai_backend": ai_var,
            "ai_choices": ai_choices,
            "ai_threads": thr_var,
            "video_decode_mode": dec_var,
            "display_resize_method": resz_var,
            "use_opencv_opencl": ocl_var,
        }

        def _commit():
            hw["ai_backend"] = self._choice_key_from(ai_choices, ai_var.get(), "cpu")
            hw["ai_threads"] = _clamp_int(thr_var.get(), 2, 1, 8)
            hw["ai_max_fps_per_cam"] = _clamp_float(aifps_var.get(), 8.0, 1.0, 30.0)
            hw["video_decode_mode"] = self._choice_key_from(dec_choices, dec_var.get(), "cpu")
            hw["display_grid_fps"] = _clamp_float(gfps_var.get(), 12.0, 3.0, 30.0)
            hw["display_detail_fps"] = _clamp_float(dfps_var.get(), 25.0, 5.0, 60.0)
            hw["display_resize_method"] = self._choice_key_from(resz_choices, resz_var.get(), "linear")
            hw["use_opencv_opencl"] = bool(ocl_var.get())

        self._page_committers.append(_commit)

        def _w_ai_combo(box, bg):
            cb = ttk.Combobox(
                box,
                textvariable=ai_var,
                values=[lbl for _, lbl in ai_choices],
                state="readonly",
                width=52,
                style="SettingsDark.TCombobox",
            )
            cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
            style_dark_combobox_popdown(cb)

            def _on_ai_select(e=None):
                _commit()
                if not self._syncing_ai_backend_var:
                    chosen_k = self._choice_key_from(ai_choices, ai_var.get(), "cpu")
                    self._select_ai_mode(chosen_k, auto_install=(chosen_k == "cuda"), prompt_confirm=True)

            cb.bind("<<ComboboxSelected>>", _on_ai_select)
            return cb

        def _w_combo(var, choices):
            def _fn(box, bg):
                cb = ttk.Combobox(
                    box,
                    textvariable=var,
                    values=[lbl for _, lbl in choices],
                    state="readonly",
                    width=52,
                    style="SettingsDark.TCombobox",
                )
                cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
                style_dark_combobox_popdown(cb)
                cb.bind("<<ComboboxSelected>>", lambda e: _commit())
                return cb
            return _fn

        def _w_spin(var, fr, to_, inc=1):
            def _fn(box, bg):
                sp = tk.Spinbox(
                    box, from_=fr, to=to_, increment=inc, textvariable=var, width=10,
                    bg="#252836", fg="#ffffff",
                    disabledbackground="#1a1c26", disabledforeground="#7d8499",
                    buttonbackground="#2f3346", relief=tk.FLAT, font=("Segoe UI", 9), command=_commit
                )
                sp.pack(side=tk.LEFT)
                return sp
            return _fn

        self._add_row(cfg_card, tr("ui.settings.hw.ai_backend_label", "AI backend:"), "hardware.ai_backend", _w_ai_combo)
        self._add_row(cfg_card, tr("ui.settings.hw.ai_threads_label", "ONNX / AI threads:"), "hardware.ai_threads", _w_spin(thr_var, 1, 8))
        self._add_row(cfg_card, tr("ui.settings.hw.ai_fps_label", "Max AI FPS per camera:"), "hardware.ai_max_fps_per_cam", _w_spin(aifps_var, 1, 30))
        self._add_row(cfg_card, tr("ui.settings.hw.decode_label", "Stream decoding:"), "hardware.video_decode_mode", _w_combo(dec_var, dec_choices))
        self._add_row(cfg_card, tr("ui.settings.hw.grid_fps_label", "Grid refresh rate (FPS):"), "hardware.display_grid_fps", _w_spin(gfps_var, 3, 30))
        self._add_row(cfg_card, tr("ui.settings.hw.detail_fps_label", "Detail view refresh (FPS):"), "hardware.display_detail_fps", _w_spin(dfps_var, 5, 60))
        self._add_row(cfg_card, tr("ui.settings.hw.resize_label", "Display resize quality:"), "hardware.display_resize_method", _w_combo(resz_var, resz_choices))

        def _w_ocl(box, bg):
            cb = tk.Checkbutton(
                box,
                text=tr("ui.settings.hw.opencl_chk", "Enable OpenCV OpenCL (GPU UMat) for image processing"),
                variable=ocl_var, command=_commit, bg=bg, fg="#ffffff", selectcolor="#252836",
                activebackground=bg, activeforeground="#ffffff", font=("Segoe UI", 9)
            )
            cb.pack(side=tk.LEFT)
            return cb

        self._add_row(cfg_card, tr("ui.settings.hw.opencl_label", "OpenCV OpenCL:"), "hardware.use_opencv_opencl", _w_ocl)

    def _safe_mode_progress(self, mode_key: str, text: str, color: str = "#ffcc00"):
        m = re.search(r"\((\d+)%\)", str(text or ""))
        pct = int(m.group(1)) if m else None

        def _upd():
            if self._is_closing:
                return
            if isinstance(self._mode_setup_status, dict) and self._mode_setup_status.get("mode") == mode_key:
                self._mode_setup_status["text"] = str(text)
                self._mode_setup_status["color"] = color
                if pct is not None:
                    self._mode_setup_status["pct"] = max(0, min(100, pct))
            if self._inspected_ai_mode != mode_key:
                return
            if self._mode_setup_lbl is not None and self._mode_setup_lbl.winfo_exists():
                self._mode_setup_lbl.configure(text=text, fg=color)
            if pct is not None and self._mode_setup_pb is not None and self._mode_setup_pb.winfo_exists():
                self._mode_setup_pb["value"] = max(0, min(100, pct))

        self._ui_queue.put((_upd, ()))

    def _open_cuda_folder(self):
        cdir = get_cuda_dir(self.cfg_mgr.base_dir)
        os.makedirs(cdir, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(cdir)
            else:
                subprocess.Popen(["xdg-open", cdir])
        except Exception as e:
            messagebox.showerror(
                tr("ui.settings.hw.cuda_dir_title", "cuda/ folder"),
                tr("ui.settings.hw.open_dir_err", "Failed to open folder:\n{path}\n{err}", path=cdir, err=e),
                parent=self.win,
            )

    def _toggle_hw_details(self):
        self._hw_details_expanded = not bool(self._hw_details_expanded)
        if self._current_node_id == "hardware" and self._caps_container is not None and self._last_caps is not None:
            self._render_caps_matrix(self._last_caps)

    def _select_ai_mode(
        self,
        mode_key: str,
        auto_install: bool = True,
        prompt_confirm: bool = True,
        confirm_fn=None,
        setup_runner=None,
    ):
        key = str(mode_key or "cpu").strip().lower()
        if key not in ("auto", "cuda", "directml", "openvino", "cpu"):
            return

        caps = self._last_caps
        if caps is None:
            try:
                caps = self.hw_monitor.probe_acceleration_capabilities(force=False)
                self._last_caps = caps
                if isinstance(caps, dict) and caps.get("cuda_libraries"):
                    self._last_cuda_status = caps.get("cuda_libraries")
            except Exception:
                caps = {}

        assessment = assess_ai_modes(self.cfg_mgr.base_dir, caps=caps)
        m_info = (assessment.get("modes") or {}).get(key) or {}
        hw_ok = bool(m_info.get("hw_supported"))

        self._inspected_ai_mode = key
        if hw_ok:
            self.draft.setdefault("hardware", {})["ai_backend"] = key
            ai_var = self._hw_widget_vars.get("ai_backend")
            ai_choices = self._hw_widget_vars.get("ai_choices") or _get_ai_backend_choices()
            if ai_var is not None:
                self._syncing_ai_backend_var = True
                try:
                    ai_var.set(self._choice_label_for(ai_choices, key))
                finally:
                    self._syncing_ai_backend_var = False
            saved_backend = str(((self.cfg_mgr.get_snapshot() or {}).get("hardware") or {}).get("ai_backend", "cpu")).strip().lower()
            if key != saved_backend:
                self._set_footer_status(
                    tr(
                        "ui.settings.hw.mode_selected_hint",
                        "AI mode selected: {mode} — click '💾 Apply' to save.",
                        mode=m_info.get("title", key.upper()),
                    ),
                    fg="#00e5ff",
                )
            else:
                self._set_footer_status(
                    tr(
                        "ui.settings.hw.mode_already_saved",
                        "AI mode: {mode} (already saved).",
                        mode=m_info.get("title", key.upper()),
                    ),
                    fg="#75e08b" if m_info.get("state") == "ready" else "#ffcc00",
                )
        else:
            self._set_footer_status(
                tr(
                    "ui.settings.hw.mode_preview_only",
                    "Preview: {headline} (active AI selection unchanged).",
                    headline=m_info.get("headline", key),
                ),
                fg="#ffcc00",
            )

        if self._current_node_id == "hardware" and self._caps_container is not None:
            self._render_caps_matrix(caps)

        plan = m_info.get("install_plan") or {}
        if auto_install and key == "cuda" and hw_ok and plan.get("can_install"):
            if self._ort_installing or self._cuda_downloading or self._autosetup_running:
                return
            todo_lines = []
            if plan.get("need_ort_pkg"):
                todo_lines.append(tr("ui.settings.hw.cuda_todo_ort", "• Install ONNX Runtime GPU package ('onnxruntime-gpu')"))
            if plan.get("need_cuda_dlls"):
                todo_lines.append(tr("ui.settings.hw.cuda_todo_dlls", "• Download missing CUDA / cuDNN libraries into ./cuda/ folder"))
            prompt_msg = tr(
                "ui.settings.hw.cuda_confirm_body",
                "NVIDIA CUDA GPU mode selected.\n\nOnly the missing steps will be performed automatically:\n{steps}\n\nExisting modules, models, and libraries will not be deleted or reinstalled.\nContinue now?",
                steps="\n".join(todo_lines),
            )
            asked = (
                True
                if not prompt_confirm
                else (confirm_fn or (lambda title, body: messagebox.askyesno(title, body, parent=self.win)))(
                    tr("ui.settings.hw.cuda_confirm_title", "NVIDIA CUDA GPU Auto-Setup"),
                    prompt_msg,
                )
            )
            if asked:
                self._start_mode_setup_async("cuda", installer_fn=setup_runner)

    def _start_mode_setup_async(self, mode_key: str, installer_fn=None, force_local_cuda: bool = False):
        if self._ort_installing or self._cuda_downloading or self._autosetup_running:
            return

        key = str(mode_key or "cpu").strip().lower()
        caps = self._last_caps
        if caps is None:
            try:
                caps = self.hw_monitor.probe_acceleration_capabilities(force=False)
                self._last_caps = caps
            except Exception:
                caps = {}

        assessment = assess_ai_modes(self.cfg_mgr.base_dir, caps=caps)
        target_mode = assessment["best_mode"] if key == "auto" else key
        minfo = (assessment.get("modes") or {}).get(target_mode) or {}
        if not minfo.get("hw_supported"):
            return

        plan = minfo.get("install_plan") or {}
        if not force_local_cuda and not plan.get("can_install"):
            self._mode_setup_status = {
                "mode": key,
                "ok": True,
                "pct": 100,
                "text": tr(
                    "ui.settings.hw.setup_already_done",
                    "✔ Everything needed for {title} is already installed (no reinstall needed).",
                    title=minfo["title"],
                ),
                "color": "#ffcc00" if plan.get("needs_restart") else "#75e08b",
            }
            if self._current_node_id == "hardware" and self._caps_container is not None:
                self._render_caps_matrix(caps)
            return

        self._ort_installing = True
        self._cuda_downloading = bool(force_local_cuda or plan.get("need_cuda_dlls"))
        self._inspected_ai_mode = key
        self._mode_setup_status = {
            "mode": key,
            "ok": None,
            "pct": 10,
            "text": tr(
                "ui.settings.hw.setup_in_progress",
                "⏳ Configuring {title} (existing modules preserved)...",
                title=minfo["title"],
            ),
            "color": "#ffcc00",
        }
        if self._current_node_id == "hardware" and self._caps_container is not None:
            self._render_caps_matrix(caps)

        def _worker():
            res = None
            err_msg = None
            try:
                if force_local_cuda and installer_fn is None:
                    dl_res = download_cuda_libraries(
                        self.cfg_mgr.base_dir,
                        progress_cb=lambda txt: self._safe_mode_progress(key, txt, "#ffcc00"),
                        include_optional=True,
                        force_into_local=True,
                    )
                    prepare_cuda_dll_environment(self.cfg_mgr.base_dir, preload=True)
                    caps_after = self.hw_monitor.refresh_all(force=True)
                    res = {
                        "ok": bool(dl_res.get("ok")),
                        "mode": key,
                        "target_mode": target_mode,
                        "ort_changed": False,
                        "cuda_downloaded": bool(dl_res.get("downloaded_packages")),
                        "restart_required": bool((caps_after or {}).get("ort_restart_required")),
                        "caps": caps_after,
                        "cuda_status": dl_res.get("status") or (caps_after or {}).get("cuda_libraries"),
                        "message": dl_res.get("message") or tr("ui.settings.hw.cuda_checked", "CUDA libraries checked."),
                    }
                else:
                    fn_setup = installer_fn or ensure_ai_backend_dependencies
                    res = fn_setup(
                        self.cfg_mgr.base_dir,
                        key,
                        hw_monitor=self.hw_monitor,
                        registry=self.registry,
                        progress_cb=lambda txt: self._safe_mode_progress(key, txt, "#ffcc00"),
                    )
            except Exception as exc:
                err_msg = str(exc)

            def _done():
                self._ort_installing = False
                self._cuda_downloading = False
                if self._is_closing:
                    return
                if err_msg is not None or not isinstance(res, dict):
                    msg_fail = tr(
                        "ui.settings.hw.setup_err",
                        "✖ Setup error: {err}",
                        err=err_msg or tr("ui.common.unknown_error", "unknown error"),
                    )
                    self._mode_setup_status = {"mode": key, "ok": False, "pct": 0, "text": msg_fail, "color": "#ff5555"}
                    if self._current_node_id == "hardware" and self._caps_container is not None and self._last_caps is not None:
                        self._render_caps_matrix(self._last_caps)
                    return

                ok_all = bool(res.get("ok"))
                restart_req = bool(res.get("restart_required"))
                if res.get("caps") is not None:
                    self._last_caps = res["caps"]
                if res.get("cuda_status") is not None:
                    self._last_cuda_status = res["cuda_status"]
                    if isinstance(self._last_caps, dict):
                        self._last_caps["cuda_libraries"] = res["cuda_status"]

                if ok_all:
                    if res.get("ort_changed") or res.get("cuda_downloaded"):
                        try:
                            self.camera_manager.inference_pool.invalidate_all()
                        except Exception:
                            pass
                    if key in ("auto", "cuda", "directml", "openvino", "cpu"):
                        self.draft.setdefault("hardware", {})["ai_backend"] = key
                        ai_var = self._hw_widget_vars.get("ai_backend")
                        ai_choices = self._hw_widget_vars.get("ai_choices") or _get_ai_backend_choices()
                        if ai_var is not None:
                            self._syncing_ai_backend_var = True
                            try:
                                ai_var.set(self._choice_label_for(ai_choices, key))
                            finally:
                                self._syncing_ai_backend_var = False

                default_msg = (
                    tr("ui.common.done_dot", "Done.")
                    if ok_all
                    else tr("ui.settings.hw.setup_failed", "Failed to complete setup.")
                )
                msg_txt = str(res.get("message") or default_msg).strip()
                res_col = "#ffcc00" if (ok_all and restart_req) else ("#75e08b" if ok_all else "#ff5555")
                self._mode_setup_status = {
                    "mode": key,
                    "ok": ok_all,
                    "pct": 100 if ok_all else 0,
                    "text": msg_txt,
                    "color": res_col,
                }
                if ok_all and restart_req:
                    self._set_footer_status(
                        tr("ui.settings.hw.setup_footer_restart", "⚠ Components installed — click 'Apply' and restart the application."),
                        fg="#ffcc00",
                    )
                elif ok_all:
                    self._set_footer_status(
                        tr("ui.settings.hw.setup_footer_ready", "✔ {mode} mode ready — click '💾 Apply' to save.", mode=target_mode.upper()),
                        fg="#75e08b",
                    )

                if self._current_node_id == "hardware" and self._caps_container is not None and self._last_caps is not None:
                    self._render_caps_matrix(self._last_caps)

            self._ui_queue.put((_done, ()))

        threading.Thread(target=_worker, daemon=True).start()

    def _safe_set_label(self, lbl, text, color):
        def _upd():
            if not self._is_closing and lbl is not None and lbl.winfo_exists():
                lbl.configure(text=text, fg=color)
        self._ui_queue.put((_upd, ()))

    @staticmethod
    def _create_hw_group_frame(
        parent,
        border_col: str,
        title_txt: str,
        title_col: str,
        meta_txt: str,
        bg: str = "#181a24",
        init_px: int = 240,
    ):
        frame = tk.Frame(
            parent,
            bg=bg,
            padx=5,
            pady=5,
            highlightthickness=1,
            highlightbackground=border_col,
        )
        hdr_box = tk.Frame(frame, bg=bg)
        hdr_box.pack(side=tk.TOP, fill=tk.X, pady=(0, 5))

        title_lbl = tk.Label(
            hdr_box,
            text="",
            fg=title_col,
            bg=bg,
            font=("Segoe UI", 8, "bold"),
            width=1,
            anchor=tk.W,
        )
        title_lbl.pack(side=tk.TOP, fill=tk.X)
        bind_single_line_ellipsis(title_lbl, full_text=title_txt, pad=4, min_px=60, initial_px=init_px)

        meta_lbl = tk.Label(
            hdr_box,
            text="",
            fg="#8f98b3",
            bg=bg,
            font=("Segoe UI", 8),
            width=1,
            anchor=tk.W,
        )
        meta_lbl.pack(side=tk.TOP, fill=tk.X)
        bind_single_line_ellipsis(meta_lbl, full_text=meta_txt, pad=4, min_px=60, initial_px=init_px)

        for hw_lbl in (hdr_box, title_lbl, meta_lbl):
            bind_hover_tooltip(
                hw_lbl,
                lambda tl=title_lbl, ml=meta_lbl: (
                    f"{getattr(tl, '_ellipsis_full_text', '')}\n{getattr(ml, '_ellipsis_full_text', '')}".strip()
                ),
                only_when_truncated=True,
                truncate_sources=(title_lbl, meta_lbl),
            )

        inner_wrap = tk.Frame(frame, bg=bg)
        inner_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        return frame, inner_wrap, title_lbl, meta_lbl

    @staticmethod
    def _create_hw_tile_frame(parent, accent_col: str, title_txt: str, sub_col: str = "#9ee8ff", initial_sub: str = None):
        tile_bg = "#222432"
        init_sub_txt = tr("ui.settings.hw.scanning", "scanning...") if initial_sub is None else str(initial_sub)
        tile = tk.Frame(
            parent,
            bg=tile_bg,
            highlightthickness=1,
            highlightbackground="#2e3244",
        )
        tk.Frame(tile, bg=accent_col, height=3).pack(fill=tk.X)
        inner = tk.Frame(tile, bg=tile_bg, padx=7, pady=6)
        inner.pack(fill=tk.BOTH, expand=True)

        hdr_lbl = tk.Label(
            inner,
            text="",
            fg="#ffffff",
            bg=tile_bg,
            font=("Segoe UI", 9, "bold"),
            width=1,
            anchor=tk.W,
        )
        hdr_lbl.pack(side=tk.TOP, fill=tk.X)
        bind_single_line_ellipsis(hdr_lbl, full_text=title_txt, pad=2, min_px=60, initial_px=200)
        bind_hover_tooltip(
            hdr_lbl,
            lambda l=hdr_lbl: str(getattr(l, "_ellipsis_full_text", "") or ""),
            only_when_truncated=True,
            truncate_sources=(hdr_lbl,),
        )

        sub_lbl = tk.Label(
            inner,
            text="",
            fg=sub_col,
            bg=tile_bg,
            font=("Segoe UI", 8, "bold"),
            width=1,
            anchor=tk.W,
        )
        sub_lbl.pack(side=tk.TOP, fill=tk.X, pady=(1, 4))
        bind_single_line_ellipsis(sub_lbl, full_text=init_sub_txt, pad=2, min_px=60, initial_px=200)
        bind_hover_tooltip(
            sub_lbl,
            lambda l=sub_lbl: str(getattr(l, "_ellipsis_full_text", "") or ""),
            only_when_truncated=True,
            truncate_sources=(sub_lbl,),
        )
        return tile, inner, tile_bg, hdr_lbl, sub_lbl

    @staticmethod
    def _build_gpu_telemetry_specs(gpus) -> list:
        unit_gb = tr("ui.unit.gb", "GB")
        unit_mb = tr("ui.unit.mb", "MB")
        gpu_list = list(gpus or [])
        if not gpu_list:
            return [{
                "key": "__empty__",
                "has_gpu": False,
                "group_title": tr("ui.settings.hw.gpu_group_single", "🎮 Graphics Card"),
                "group_meta": tr("ui.settings.hw.gpu_none_meta", "No hardware GPU detected"),
                "gpu_title": tr("ui.settings.hw.gpu_tile_single", "Graphics Card (GPU)"),
                "gpu_sub": tr("ui.settings.hw.gpu_none_sub", "Not detected"),
                "gpu_text": tr("ui.settings.hw.gpu_none_text", "GPU acceleration unavailable\nRunning baseline CPU mode"),
                "gpu_value": 0.0,
                "has_vram": False,
                "vram_title": "",
                "vram_sub": "",
                "vram_text": "",
                "vram_value": 0.0,
            }]

        def _fmt_mem(used_mb: float, tot_mb: float, free_mb: float):
            if tot_mb >= 1024.0:
                return f"{used_mb / 1024.0:.2f}", f"{tot_mb / 1024.0:.2f}", f"{free_mb / 1024.0:.2f}", unit_gb
            return f"{used_mb:.0f}", f"{tot_mb:.0f}", f"{free_mb:.0f}", unit_mb

        multi = len(gpu_list) > 1
        specs = []
        for idx, g in enumerate(gpu_list):
            num = idx + 1
            group_title = (
                tr("ui.settings.hw.gpu_group_num", "🎮 Graphics Card #{n}", n=num)
                if multi
                else tr("ui.settings.hw.gpu_group_single", "🎮 Graphics Card")
            )
            gpu_title = (
                tr("ui.settings.hw.gpu_tile_num", "Graphics Card (GPU #{n})", n=num)
                if multi
                else tr("ui.settings.hw.gpu_tile_single", "Graphics Card (GPU)")
            )
            vram_title = (
                tr("ui.settings.hw.vram_tile_num", "Video Memory (VRAM #{n})", n=num)
                if multi
                else tr("ui.settings.hw.vram_tile_single", "Video Memory (VRAM)")
            )

            vendor = str(g.get("vendor") or "").strip()
            name = str(g.get("name") or "GPU").strip()
            if vendor and vendor != "Other" and vendor.lower() not in name.lower():
                disp_name = f"[{vendor}] {name}"
            else:
                disp_name = name

            drv = str(g.get("driver") or "").strip()
            live = bool(g.get("live_metrics"))
            v_tot_raw = g.get("vram_total_mb")
            v_used_raw = g.get("vram_used_mb")
            has_vram = bool(live and v_used_raw is not None and v_tot_raw is not None and float(v_tot_raw) > 0)

            meta_base = (
                tr("ui.settings.hw.gpu_meta_with_vram", "Graphics processor and video memory")
                if has_vram
                else tr("ui.settings.hw.gpu_meta_only", "Graphics processor (GPU)")
            )
            if drv:
                drv_s = tr("ui.settings.hw.drv_short", "Drv. {drv}", drv=drv)
                group_meta = f"{meta_base} • {drv_s}"
            else:
                group_meta = meta_base

            sub_parts = [disp_name]
            if not has_vram and drv:
                sub_parts.append(tr("ui.settings.hw.drv_short", "Drv. {drv}", drv=drv))
            if not has_vram and v_tot_raw is not None and float(v_tot_raw) > 0:
                vt = float(v_tot_raw)
                v_str = f"{vt / 1024.0:.2f} {unit_gb}" if vt >= 1024.0 else f"{vt:.0f} {unit_mb}"
                sub_parts.append(f"VRAM {v_str}")
            gpu_sub = " • ".join(sub_parts)

            if live:
                util = g.get("gpu_util_pct")
                gpu_val = min(100.0, max(0.0, float(util))) if util is not None else 0.0
                util_s = f"{float(util):.0f}%" if util is not None else "—"
                line1 = tr("ui.settings.hw.gpu_load", "GPU load: {pct}", pct=util_s)
                codec_parts = []
                if g.get("enc_util_pct") is not None:
                    codec_parts.append(f"ENC: {float(g['enc_util_pct']):.0f}%")
                if g.get("dec_util_pct") is not None:
                    codec_parts.append(f"DEC: {float(g['dec_util_pct']):.0f}%")
                line2 = (
                    "  |  ".join(codec_parts)
                    if codec_parts
                    else tr("ui.settings.hw.gpu_vid_ready", "Hardware video acceleration ready")
                )
                gpu_text = f"{line1}\n{line2}"
            else:
                gpu_val = 0.0
                gpu_text = tr("ui.settings.hw.gpu_no_live_text", "Load: unavailable\nActive graphics adapter")

            vram_sub = ""
            vram_text = ""
            vram_val = 0.0
            if has_vram:
                v_tot = float(v_tot_raw)
                v_used = max(0.0, float(v_used_raw))
                v_free_raw = g.get("vram_free_mb")
                v_free = max(0.0, float(v_free_raw) if v_free_raw is not None else (v_tot - v_used))
                vram_val = min(100.0, max(0.0, (v_used / v_tot) * 100.0))
                u_s, t_s, f_s, unit = _fmt_mem(v_used, v_tot, v_free)
                vram_sub = tr("ui.settings.hw.total_mem_val", "Total: {val} {unit}", val=t_s, unit=unit)
                vram_text = tr(
                    "ui.settings.hw.vram_usage",
                    "Used: {used} {unit} ({pct:.0f}%)\nFree: {free} {unit}",
                    used=u_s,
                    unit=unit,
                    pct=vram_val,
                    free=f_s,
                )

            specs.append({
                "key": f"{idx}:{vendor}:{name}",
                "has_gpu": True,
                "group_title": group_title,
                "group_meta": group_meta,
                "gpu_title": gpu_title,
                "gpu_sub": gpu_sub,
                "gpu_text": gpu_text,
                "gpu_value": gpu_val,
                "has_vram": has_vram,
                "vram_title": vram_title,
                "vram_sub": vram_sub,
                "vram_text": vram_text,
                "vram_value": vram_val,
            })
        return specs

    def _relayout_hw_tiles(self, avail_w=None, force: bool = False):
        tl = self._telemetry_labels
        if not tl:
            return
        wrap = tl.get("hw_tiles_wrap")
        if wrap is None or not wrap.winfo_exists():
            return

        hw_groups = []
        sys_g = tl.get("sys_group")
        if isinstance(sys_g, dict) and sys_g.get("frame") is not None and sys_g["frame"].winfo_exists():
            hw_groups.append(sys_g)
        for gg in (tl.get("gpu_groups") or []):
            gf = gg.get("frame") if isinstance(gg, dict) else None
            if gf is not None and gf.winfo_exists():
                hw_groups.append(gg)
        if not hw_groups:
            return

        if avail_w is None or int(avail_w) <= 40:
            try:
                cur_w = int(wrap.winfo_width() or 0)
            except Exception:
                cur_w = 0
            w = cur_w if cur_w > 40 else 720
        else:
            w = int(avail_w)

        max_slots = max(1, w // 150)
        group_spans = [min(len(ge["tiles"]), max_slots) for ge in hw_groups]

        rows = []
        cur_row = []
        cur_slots = 0
        for ge, g_span in zip(hw_groups, group_spans):
            if cur_row and (cur_slots + g_span) > max_slots:
                rows.append(cur_row)
                cur_row = []
                cur_slots = 0
            cur_row.append((ge, g_span))
            cur_slots += g_span
        if cur_row:
            rows.append(cur_row)

        max_g_cols = max(len(r) for r in rows)
        col_weights = []
        col_compatible = True
        for c_i in range(max_g_cols):
            spans_at_c = {r[c_i][1] for r in rows if c_i < len(r)}
            if len(spans_at_c) != 1:
                col_compatible = False
                break
            col_weights.append(next(iter(spans_at_c)))

        if col_compatible:
            cols = max_g_cols
        else:
            total_span = sum(group_spans)
            cols = max(1, min(total_span, max_slots))
            col_weights = [1] * cols

        state = tl.setdefault("hw_layout_state", {"sig": None, "prev_cols": 0, "prev_rows": 0})
        grp_sig = tuple((ge["key"], len(ge["tiles"]), id(ge["frame"])) for ge in hw_groups)
        new_sig = (col_compatible, tuple(col_weights), max_slots, grp_sig)
        if not force and state.get("sig") == new_sig:
            return
        state["sig"] = new_sig

        prev_cols = int(state.get("prev_cols") or 0)
        state["prev_cols"] = cols
        for c_idx in range(max(cols, prev_cols)):
            wrap.grid_columnconfigure(
                c_idx,
                weight=col_weights[c_idx] if c_idx < cols else 0,
                uniform="hw_slot" if c_idx < cols else "",
            )

        used_rows = len(rows)
        for cur_r, row_items in enumerate(rows):
            cur_slot = 0
            tp = 0 if cur_r == 0 else 6
            for idx_in_row, (ge, g_span) in enumerate(row_items):
                if col_compatible:
                    col_pos = idx_in_row
                    span_cols = 1
                    lp = 0 if idx_in_row == 0 else 4
                    rp = 0 if idx_in_row == (cols - 1) else 4
                else:
                    col_pos = cur_slot
                    span_cols = g_span
                    lp = 0 if cur_slot == 0 else 4
                    rp = 0 if (cur_slot + g_span) >= cols else 4
                    cur_slot += g_span

                ge["frame"].grid(
                    row=cur_r,
                    column=col_pos,
                    columnspan=span_cols,
                    sticky="nsew",
                    padx=(lp, rp),
                    pady=(tp, 0),
                )

                iw = ge["inner_wrap"]
                tlist = ge["tiles"]
                in_cols = max(1, min(len(tlist), g_span))
                max_in_cfg = max(in_cols, int(ge.get("prev_in_cols") or 0))
                ge["prev_in_cols"] = in_cols
                for ic_i in range(max_in_cfg):
                    iw.grid_columnconfigure(
                        ic_i,
                        weight=1 if ic_i < in_cols else 0,
                        uniform=ge["inner_uniform"] if ic_i < in_cols else "",
                    )
                in_rows = max(1, (len(tlist) + in_cols - 1) // in_cols)
                max_in_r = max(in_rows, int(ge.get("prev_in_rows") or 0))
                ge["prev_in_rows"] = in_rows
                for ir_i in range(max_in_r):
                    iw.grid_rowconfigure(ir_i, weight=1 if ir_i < in_rows else 0)
                for tidx, tf in enumerate(tlist):
                    ir, ic = divmod(tidx, in_cols)
                    ilp = 0 if ic == 0 else 3
                    irp = 0 if ic == (in_cols - 1) else 3
                    itp = 0 if ir == 0 else 5
                    tf.grid(row=ir, column=ic, sticky="nsew", padx=(ilp, irp), pady=(itp, 0))

        prev_rows = int(state.get("prev_rows") or 0)
        state["prev_rows"] = used_rows
        for r_i in range(max(used_rows, prev_rows)):
            wrap.grid_rowconfigure(r_i, weight=1 if r_i < used_rows else 0)

    @staticmethod
    def _format_phys_disk_size(size_gb) -> str:
        if size_gb is None:
            return ""
        try:
            v = float(size_gb)
        except Exception:
            return ""
        if v <= 0:
            return ""
        if v >= 1024.0:
            return f"{v / 1024.0:.2f} {tr('ui.unit.tb', 'TB')}"
        return f"{v:.0f} {tr('ui.unit.gb', 'GB')}"

    def _tick_telemetry(self):
        self._cancel_telemetry_timer()
        if self._is_closing or self._current_node_id != "hardware" or not self._telemetry_labels:
            return
        cached = getattr(self, "_cached_hw_live_metrics", None)
        if isinstance(cached, dict) and not self._telemetry_labels.get("_rendered_once"):
            self._render_telemetry_metrics(cached)
        if getattr(self, "_telemetry_in_flight", False):
            return
        self._telemetry_in_flight = True
        gen = int(getattr(self, "_telemetry_poll_gen", 0))

        def _bg_metrics():
            m = None
            try:
                m = self.hw_monitor.get_live_metrics(include_disks=True)
            except TypeError:
                try:
                    m = self.hw_monitor.get_live_metrics()
                except Exception:
                    m = None
            except Exception:
                m = None

            def _apply_metrics():
                self._telemetry_in_flight = False
                if (
                    self._is_closing
                    or gen != int(getattr(self, "_telemetry_poll_gen", 0))
                    or self._current_node_id != "hardware"
                    or not self._telemetry_labels
                ):
                    return
                if isinstance(m, dict):
                    self._cached_hw_live_metrics = m
                    self._render_telemetry_metrics(m)
                if not self._is_closing and self._current_node_id == "hardware":
                    self._telemetry_after_id = self.win.after(1500, self._tick_telemetry)

            try:
                self._ui_queue.put((_apply_metrics, ()))
            except Exception:
                self._telemetry_in_flight = False

        threading.Thread(target=_bg_metrics, daemon=True).start()

    def _render_telemetry_metrics(self, m: dict):
        if self._is_closing or self._current_node_id != "hardware" or not self._telemetry_labels:
            return
        try:
            tl = self._telemetry_labels
            tl["_rendered_once"] = True
            cpu = m["cpu"]
            ram = m["ram"]
            gpus = m["gpus"]
            disks = m["disks"]

            unit_gb = tr("ui.unit.gb", "GB")
            unit_mb = tr("ui.unit.mb", "MB")
            unit_mhz = tr("ui.unit.mhz", "MHz")

            cores_txt = (
                tr("ui.settings.hw.cpu_cores_both", "{phys}c / {logi}t", phys=cpu["physical_cores"], logi=cpu["logical_threads"])
                if cpu["physical_cores"]
                else tr("ui.settings.hw.cpu_cores_threads", "{logi}t", logi=cpu["logical_threads"])
            )
            freq_txt = f" @ {int(cpu['freq_mhz'])} {unit_mhz}" if cpu.get("freq_mhz") else ""
            cpu_sub_txt = str(cpu.get("name") or "CPU")
            if tl.get("cpu_sub_lbl") is not None and tl.get("last_cpu_sub") != cpu_sub_txt:
                set_single_line_ellipsis_text(tl["cpu_sub_lbl"], cpu_sub_txt)
                tl["last_cpu_sub"] = cpu_sub_txt
            cpu_txt = (
                f"{cores_txt}{freq_txt}\n"
                + tr("ui.settings.hw.cpu_load_line", "Total: {tot:.1f}% | App: {proc:.1f}%", tot=cpu["usage_pct"], proc=cpu["process_pct"])
            )
            if str(tl["cpu_lbl"].cget("text")) != cpu_txt:
                tl["cpu_lbl"].configure(text=cpu_txt)
            tl["cpu_pb"]["value"] = min(100, max(0, cpu["usage_pct"]))

            ram_sub_txt = tr("ui.settings.hw.total_mem_val", "Total: {val} {unit}", val=f"{ram['total_gb']:.2f}", unit=unit_gb)
            if tl.get("ram_sub_lbl") is not None and tl.get("last_ram_sub") != ram_sub_txt:
                set_single_line_ellipsis_text(tl["ram_sub_lbl"], ram_sub_txt)
                tl["last_ram_sub"] = ram_sub_txt
            ram_txt = tr(
                "ui.settings.hw.ram_usage",
                "Used: {used:.2f} {unit_gb} ({pct:.0f}%)\nFree: {free:.1f} {unit_gb} | App: {proc:.0f} {unit_mb}",
                used=ram["used_gb"],
                pct=ram["percent"],
                free=ram["free_gb"],
                proc=ram["process_mb"],
                unit_gb=unit_gb,
                unit_mb=unit_mb,
            )
            if str(tl["ram_lbl"].cget("text")) != ram_txt:
                tl["ram_lbl"].configure(text=ram_txt)
            tl["ram_pb"]["value"] = min(100, max(0, ram["percent"]))

            hw_wrap = tl["hw_tiles_wrap"]
            gpu_specs = self._build_gpu_telemetry_specs(gpus)
            new_gpu_sig = tuple((s["key"], bool(s["has_vram"]), bool(s["has_gpu"])) for s in gpu_specs)
            gpu_rows = tl.get("gpu_rows")
            if not isinstance(gpu_rows, list):
                gpu_rows = []
                tl["gpu_rows"] = gpu_rows
            gpu_groups = tl.get("gpu_groups")
            if not isinstance(gpu_groups, list):
                gpu_groups = []
                tl["gpu_groups"] = gpu_groups

            if tl.get("gpu_sig") != new_gpu_sig or len(gpu_rows) != len(gpu_specs):
                had_prev_gpus = tl.get("gpu_sig") is not None

                def _rebuild_gpus():
                    if not hw_wrap.winfo_exists():
                        return
                    for old_g in list(gpu_groups):
                        old_f = old_g.get("frame")
                        if old_f is not None and old_f.winfo_exists():
                            old_f.destroy()
                    gpu_groups.clear()
                    gpu_rows.clear()

                    gpu_grp_bg = "#181a24"
                    for gidx, spec in enumerate(gpu_specs):
                        has_g = bool(spec["has_gpu"])
                        grp_border = "#634299" if has_g else "#383d52"
                        grp_title_col = "#d0b8ff" if has_g else "#9ba3b8"
                        tile_cnt = 2 if spec["has_vram"] else 1
                        g_frame, g_grp_inner, g_grp_title_lbl, g_grp_meta_lbl = self._create_hw_group_frame(
                            hw_wrap,
                            border_col=grp_border,
                            title_txt=spec["group_title"],
                            title_col=grp_title_col,
                            meta_txt=spec["group_meta"],
                            bg=gpu_grp_bg,
                            init_px=max(145, 160 * tile_cnt),
                        )

                        g_accent = "#b388ff" if has_g else "#5e6478"
                        g_sub_col = "#d0b8ff" if has_g else "#8f98b3"
                        g_tile, g_inner, tbg, g_title_lbl, g_sub_lbl = self._create_hw_tile_frame(
                            g_grp_inner,
                            g_accent,
                            spec["gpu_title"],
                            sub_col=g_sub_col,
                            initial_sub=spec["gpu_sub"],
                        )

                        g_lbl = tk.Label(
                            g_inner,
                            text=spec["gpu_text"],
                            fg="#d5dae8",
                            bg=tbg,
                            font=("Segoe UI", 8),
                            anchor=tk.W,
                            justify=tk.LEFT,
                            wraplength=200,
                        )
                        g_lbl.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
                        self._bind_auto_wrap(g_lbl, initial=200, min_wrap=105, pad=4)

                        g_pb = ttk.Progressbar(g_inner, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
                        g_pb.pack(side=tk.BOTTOM, fill=tk.X)
                        g_pb["value"] = spec["gpu_value"]

                        grp_tiles = [g_tile]
                        v_tile = None
                        v_title_lbl = None
                        v_sub_lbl = None
                        v_lbl = None
                        v_pb = None
                        if spec["has_vram"]:
                            v_tile, v_inner, vtbg, v_title_lbl, v_sub_lbl = self._create_hw_tile_frame(
                                g_grp_inner,
                                g_accent,
                                spec["vram_title"],
                                sub_col=g_sub_col,
                                initial_sub=spec["vram_sub"],
                            )

                            v_lbl = tk.Label(
                                v_inner,
                                text=spec["vram_text"],
                                fg="#d5dae8",
                                bg=vtbg,
                                font=("Segoe UI", 8),
                                anchor=tk.W,
                                justify=tk.LEFT,
                                wraplength=200,
                            )
                            v_lbl.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
                            self._bind_auto_wrap(v_lbl, initial=200, min_wrap=105, pad=4)

                            v_pb = ttk.Progressbar(v_inner, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
                            v_pb.pack(side=tk.BOTTOM, fill=tk.X)
                            v_pb["value"] = spec["vram_value"]
                            grp_tiles.append(v_tile)

                        gpu_groups.append({
                            "key": f"gpu:{gidx}:{spec['key']}",
                            "frame": g_frame,
                            "inner_wrap": g_grp_inner,
                            "inner_uniform": f"hw_gpu_inner_{gidx}",
                            "title_lbl": g_grp_title_lbl,
                            "meta_lbl": g_grp_meta_lbl,
                            "tiles": grp_tiles,
                            "prev_in_cols": 0,
                            "prev_in_rows": 0,
                        })

                        gpu_rows.append({
                            "key": spec["key"],
                            "group_frame": g_frame,
                            "group_meta_lbl": g_grp_meta_lbl,
                            "tile": g_tile,
                            "vram_tile": v_tile,
                            "gpu_title_lbl": g_title_lbl,
                            "gpu_sub_lbl": g_sub_lbl,
                            "gpu_lbl": g_lbl,
                            "gpu_pb": g_pb,
                            "vram_title_lbl": v_title_lbl,
                            "vram_sub_lbl": v_sub_lbl,
                            "vram_lbl": v_lbl,
                            "vram_pb": v_pb,
                            "last_group_meta": spec["group_meta"],
                            "last_gpu_sub": spec["gpu_sub"],
                            "last_gpu_text": spec["gpu_text"],
                            "last_vram_sub": spec["vram_sub"],
                            "last_vram_text": spec["vram_text"],
                        })
                    tl["gpu_sig"] = new_gpu_sig
                    self._relayout_hw_tiles(force=True)

                if self.scroll_panel is not None and had_prev_gpus:
                    self.scroll_panel.preserve_scroll_during(_rebuild_gpus)
                else:
                    _rebuild_gpus()
            else:
                for spec, rinfo in zip(gpu_specs, gpu_rows):
                    if rinfo.get("last_group_meta") != spec["group_meta"] and rinfo.get("group_meta_lbl") is not None:
                        set_single_line_ellipsis_text(rinfo["group_meta_lbl"], spec["group_meta"])
                        rinfo["last_group_meta"] = spec["group_meta"]
                    if rinfo.get("last_gpu_sub") != spec["gpu_sub"] and rinfo.get("gpu_sub_lbl") is not None:
                        set_single_line_ellipsis_text(rinfo["gpu_sub_lbl"], spec["gpu_sub"])
                        rinfo["last_gpu_sub"] = spec["gpu_sub"]
                    if rinfo["last_gpu_text"] != spec["gpu_text"]:
                        rinfo["gpu_lbl"].configure(text=spec["gpu_text"])
                        rinfo["last_gpu_text"] = spec["gpu_text"]
                    rinfo["gpu_pb"]["value"] = spec["gpu_value"]
                    if spec["has_vram"] and rinfo.get("vram_lbl") is not None and rinfo.get("vram_pb") is not None:
                        if rinfo.get("last_vram_sub") != spec["vram_sub"] and rinfo.get("vram_sub_lbl") is not None:
                            set_single_line_ellipsis_text(rinfo["vram_sub_lbl"], spec["vram_sub"])
                            rinfo["last_vram_sub"] = spec["vram_sub"]
                        if rinfo["last_vram_text"] != spec["vram_text"]:
                            rinfo["vram_lbl"].configure(text=spec["vram_text"])
                            rinfo["last_vram_text"] = spec["vram_text"]
                        rinfo["vram_pb"]["value"] = spec["vram_value"]

            df = tl["disks_frame"]
            bg = str(df.cget("bg"))
            is_op_mode = self._is_draft_operator_mode()
            cur_arch = self._get_effective_archive_root()

            def _disp_media(m_val: str) -> str:
                s_val = str(m_val or "").strip()
                if not s_val or s_val.lower() in ("disk", "диск"):
                    return tr("hw.disk.media_generic", "Disk")
                return s_val

            if is_op_mode:
                arch_lbl_txt = tr(
                    "ui.settings.hw.disk_arch_op",
                    "Saved archive folder (Server Mode): {path}  —  disk writes are disabled in Operator Mode",
                    path=cur_arch,
                )
            else:
                arch_lbl_txt = tr(
                    "ui.settings.hw.disk_arch_cur",
                    "Current archive folder: {path}",
                    path=cur_arch,
                )
            disks = sorted(disks or [], key=lambda item: str(item.get("mount") or "").upper())
            new_mounts = tuple(d["mount"] for d in disks)
            new_disks_sig = (
                is_op_mode,
                tuple(
                    (
                        d["mount"],
                        str(d.get("phys_id") or ""),
                        str(d.get("phys_model") or ""),
                        str(d.get("phys_size_gb") or ""),
                    )
                    for d in disks
                ),
            )
            disk_rows = tl.get("disk_rows")
            if not isinstance(disk_rows, dict):
                disk_rows = {}
                tl["disk_rows"] = disk_rows
            phys_groups_ref = tl.get("phys_groups")
            if not isinstance(phys_groups_ref, list):
                phys_groups_ref = []
                tl["phys_groups"] = phys_groups_ref

            def _make_set_drive_cb(m_path):
                return lambda: self._choose_archive_folder_for_drive(m_path)

            if tl.get("disks_sig") != new_disks_sig or len(disk_rows) != len(disks):
                def _rebuild_disks():
                    if not df.winfo_exists():
                        return
                    for ch in list(df.winfo_children()):
                        ch.destroy()
                    disk_rows.clear()
                    phys_groups_ref.clear()

                    hdr_disk_txt = (
                        tr(
                            "ui.settings.hw.disk_hdr_op",
                            "Drives and archive space (Operator Mode — disk writes and folder selection locked):",
                        )
                        if is_op_mode
                        else tr(
                            "ui.settings.hw.disk_hdr_srv",
                            "Drives and archive space (partitions grouped by physical drive; click a drive to choose folder):",
                        )
                    )
                    hdr_disk_lbl = tk.Label(
                        df,
                        text=hdr_disk_txt,
                        fg="#ffcc00" if is_op_mode else "#e6eaf5",
                        bg=bg,
                        font=("Segoe UI", 9, "bold"),
                        anchor=tk.W,
                        justify=tk.LEFT,
                        wraplength=440,
                    )
                    hdr_disk_lbl.pack(fill=tk.X, pady=(2, 2))
                    self._bind_auto_wrap(hdr_disk_lbl, initial=440, min_wrap=220)

                    disk_arch_lbl = tk.Label(
                        df,
                        text=arch_lbl_txt,
                        fg="#ffcc00" if is_op_mode else "#9ee8ff",
                        bg=bg,
                        font=("Segoe UI", 8),
                        anchor=tk.W,
                        justify=tk.LEFT,
                        wraplength=440,
                    )
                    disk_arch_lbl.pack(fill=tk.X, pady=(0, 6))
                    self._bind_auto_wrap(disk_arch_lbl, initial=440, min_wrap=220)
                    tl["disk_arch_lbl"] = disk_arch_lbl
                    tl["last_disk_arch_txt"] = arch_lbl_txt

                    if not disks:
                        tk.Label(
                            df,
                            text=tr("ui.settings.hw.disks_none", "No storage drives detected."),
                            fg="#9ba3b8",
                            bg=bg,
                            font=("Segoe UI", 9),
                            anchor=tk.W,
                        ).pack(fill=tk.X, pady=(0, 2))
                        tl["disks_mounts"] = new_mounts
                        tl["disks_sig"] = new_disks_sig
                        return

                    # Групуємо логічні розділи за фізичним диском (зі збереженням порядку)
                    grouped_phys = []
                    group_by_pid = {}
                    for d in disks:
                        mount = d["mount"]
                        pid = str(d.get("phys_id") or "").strip() or f"mount:{mount}"
                        if pid not in group_by_pid:
                            grp = {
                                "phys_id": pid,
                                "phys_model": str(d.get("phys_model") or "").strip(),
                                "phys_size_gb": d.get("phys_size_gb"),
                                "media": str(d.get("media") or "Disk").strip(),
                                "disks": [],
                            }
                            group_by_pid[pid] = grp
                            grouped_phys.append(grp)
                        else:
                            grp = group_by_pid[pid]
                            if not grp["phys_model"] and d.get("phys_model"):
                                grp["phys_model"] = str(d["phys_model"]).strip()
                            if not grp["phys_size_gb"] and d.get("phys_size_gb"):
                                grp["phys_size_gb"] = d["phys_size_gb"]
                            if grp["media"] in ("", "Disk", "Диск") and d.get("media"):
                                grp["media"] = str(d["media"]).strip()
                        group_by_pid[pid]["disks"].append(d)

                    groups_wrap = tk.Frame(df, bg=bg)
                    groups_wrap.pack(fill=tk.X)

                    for gidx, grp in enumerate(grouped_phys):
                        part_disks = grp["disks"]
                        has_arch_in_grp = any(self._is_path_on_mount(cur_arch, pd["mount"]) for pd in part_disks)
                        is_multi_part = len(part_disks) > 1
                        phys_bg = "#181a24"
                        phys_border = "#2d7a4d" if has_arch_in_grp else ("#3a435e" if is_multi_part else "#2c3042")

                        phys_frame = tk.Frame(
                            groups_wrap,
                            bg=phys_bg,
                            padx=5,
                            pady=5,
                            highlightthickness=1,
                            highlightbackground=phys_border,
                        )

                        p_model = grp["phys_model"]
                        p_media = _disp_media(grp["media"])
                        p_size_s = self._format_phys_disk_size(grp["phys_size_gb"])
                        meta_items = [p_media]
                        if p_size_s:
                            meta_items.append(p_size_s)
                        if is_multi_part:
                            meta_items.append(tr("ui.settings.hw.disk_parts", "{n} part.", n=len(part_disks)))

                        if p_model:
                            phys_title_txt = f"💿 {p_model}"
                        else:
                            m_list = ", ".join(pd["mount"].rstrip("\\") for pd in part_disks)
                            phys_title_txt = tr(
                                "ui.settings.hw.phys_disk_fallback",
                                "💿 Physical drive ({mounts})",
                                mounts=m_list,
                            )
                        phys_meta_txt = " • ".join(meta_items)
                        phys_full_tip = f"{phys_title_txt}\n{phys_meta_txt}"

                        phys_hdr_col = "#9ee8ff" if is_multi_part else "#e6eaf5"
                        phys_hdr_box = tk.Frame(phys_frame, bg=phys_bg)
                        phys_hdr_box.pack(side=tk.TOP, fill=tk.X, pady=(0, 5))

                        init_hdr_px = max(145, 152 * len(part_disks))
                        phys_title_lbl = tk.Label(
                            phys_hdr_box,
                            text="",
                            fg=phys_hdr_col,
                            bg=phys_bg,
                            font=("Segoe UI", 8, "bold"),
                            width=1,
                            anchor=tk.W,
                        )
                        phys_title_lbl.pack(side=tk.TOP, fill=tk.X)
                        bind_single_line_ellipsis(
                            phys_title_lbl,
                            full_text=phys_title_txt,
                            pad=4,
                            min_px=60,
                            initial_px=init_hdr_px,
                        )

                        phys_meta_lbl = tk.Label(
                            phys_hdr_box,
                            text="",
                            fg="#8f98b3",
                            bg=phys_bg,
                            font=("Segoe UI", 8),
                            width=1,
                            anchor=tk.W,
                        )
                        phys_meta_lbl.pack(side=tk.TOP, fill=tk.X)
                        bind_single_line_ellipsis(
                            phys_meta_lbl,
                            full_text=phys_meta_txt,
                            pad=4,
                            min_px=60,
                            initial_px=init_hdr_px,
                        )

                        for hw_lbl in (phys_hdr_box, phys_title_lbl, phys_meta_lbl):
                            bind_hover_tooltip(
                                hw_lbl,
                                phys_full_tip,
                                only_when_truncated=True,
                                truncate_sources=(phys_title_lbl, phys_meta_lbl),
                            )

                        inner_wrap = tk.Frame(phys_frame, bg=phys_bg)
                        inner_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

                        grp_tiles = []
                        for d in part_disks:
                            mount = d["mount"]
                            is_arch_drive = self._is_path_on_mount(cur_arch, mount)
                            drive_cb = _make_set_drive_cb(mount)
                            tile_bg = "#222432"
                            tile_cursor = "arrow" if is_op_mode else "hand2"
                            tile = tk.Frame(
                                inner_wrap,
                                bg=tile_bg,
                                padx=7,
                                pady=6,
                                highlightthickness=1,
                                highlightbackground="#2d7a4d" if is_arch_drive else "#2e3244",
                                cursor=tile_cursor,
                            )
                            grp_tiles.append(tile)

                            raw_media = str(d.get("media") or "Disk")
                            badge_txt = f"[{_disp_media(raw_media)}]"
                            badge_col = "#00e5ff" if "SSD" in raw_media.upper() else "#ffcc00"
                            fs_txt = str(d.get("fs") or "").strip()
                            pct_val = min(100.0, max(0.0, float(d.get("percent") or 0.0)))
                            info_txt = tr(
                                "ui.settings.hw.disk_tile_info",
                                "Free: {free:.1f} {unit}\nTotal: {tot:.1f} {unit} ({pct:.0f}%)",
                                free=d["free_gb"],
                                tot=d["total_gb"],
                                pct=pct_val,
                                unit=unit_gb,
                            )
                            if is_op_mode:
                                btn_txt = tr("ui.settings.hw.disk_btn_locked", "🔒 Writes disabled")
                                btn_bg = "#242634"
                                btn_fg = "#8d95ab"
                            else:
                                btn_txt = (
                                    tr("ui.settings.hw.disk_btn_current", "★ Current archive")
                                    if is_arch_drive
                                    else tr("ui.settings.hw.disk_btn_choose", "📁 Choose folder")
                                )
                                btn_bg = "#1e442c" if is_arch_drive else "#2e3142"
                                btn_fg = "#75e08b" if is_arch_drive else "#00e5ff"

                            hdr_row = tk.Frame(tile, bg=tile_bg, cursor=tile_cursor)
                            hdr_row.pack(side=tk.TOP, fill=tk.X)
                            tk.Label(
                                hdr_row, text=f"{mount}", fg="#ffffff", bg=tile_bg,
                                font=("Consolas", 10, "bold"), anchor=tk.W, cursor=tile_cursor
                            ).pack(side=tk.LEFT)
                            media_lbl = tk.Label(
                                hdr_row, text=badge_txt, fg=badge_col, bg=tile_bg,
                                font=("Segoe UI", 8, "bold"), anchor=tk.W, cursor=tile_cursor
                            )
                            media_lbl.pack(side=tk.LEFT, padx=(4, 2))
                            fs_lbl = tk.Label(
                                hdr_row, text=fs_txt, fg="#9ba3b8", bg=tile_bg,
                                font=("Segoe UI", 8), anchor=tk.E, cursor=tile_cursor
                            )
                            fs_lbl.pack(side=tk.RIGHT)

                            info_lbl = tk.Label(
                                tile, text=info_txt, fg="#d5dae8", bg=tile_bg,
                                font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=150, cursor=tile_cursor
                            )
                            info_lbl.pack(side=tk.TOP, fill=tk.X, pady=(4, 4))
                            self._bind_auto_wrap(info_lbl, initial=150, min_wrap=105, pad=14)

                            btn = tk.Button(
                                tile, text=btn_txt, command=drive_cb,
                                state=tk.DISABLED if is_op_mode else tk.NORMAL,
                                bg=btn_bg, fg=btn_fg,
                                disabledforeground="#8d95ab",
                                relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=5, pady=3, cursor=tile_cursor
                            )
                            btn.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

                            disk_pb = ttk.Progressbar(tile, maximum=100, style="SettingsDark.Horizontal.TProgressbar", cursor=tile_cursor)
                            disk_pb.pack(side=tk.BOTTOM, fill=tk.X, pady=(2, 0))
                            disk_pb["value"] = pct_val

                            if not is_op_mode:
                                self._bind_tile_click(tile, drive_cb, skip_types=(tk.Button,))

                            disk_rows[mount] = {
                                "phys_frame": phys_frame,
                                "tile": tile,
                                "media_lbl": media_lbl,
                                "fs_lbl": fs_lbl,
                                "info_lbl": info_lbl,
                                "disk_pb": disk_pb,
                                "btn": btn,
                                "last_media": (badge_txt, badge_col),
                                "last_fs": fs_txt,
                                "last_info": info_txt,
                                "last_pct": pct_val,
                                "last_arch": is_arch_drive,
                            }

                        phys_groups_ref.append({
                            "phys_id": grp["phys_id"],
                            "frame": phys_frame,
                            "inner_wrap": inner_wrap,
                            "inner_uniform": f"disk_inner_{gidx}",
                            "tiles": grp_tiles,
                            "mounts": [pd["mount"] for pd in part_disks],
                            "is_multi": is_multi_part,
                            "prev_in_cols": 0,
                            "prev_in_rows": 0,
                        })

                    layout_state = {"sig": None, "prev_cols": 0}

                    def _relayout_disk_groups(avail_w: int):
                        if not phys_groups_ref or not groups_wrap.winfo_exists():
                            return
                        w = int(avail_w) if int(avail_w) > 40 else 720
                        max_slots = max(1, w // 160)
                        group_spans = [min(len(ge["tiles"]), max_slots) for ge in phys_groups_ref]
                        total_span = sum(group_spans)
                        cols = max(1, min(total_span, max_slots))
                        if layout_state["sig"] == (cols, max_slots):
                            return
                        layout_state["sig"] = (cols, max_slots)

                        max_c_cfg = max(cols, layout_state["prev_cols"])
                        layout_state["prev_cols"] = cols
                        for c_idx in range(max_c_cfg):
                            groups_wrap.grid_columnconfigure(
                                c_idx,
                                weight=1 if c_idx < cols else 0,
                                uniform="disk_slot" if c_idx < cols else "",
                            )

                        cur_r = 0
                        cur_c = 0
                        for ge, g_span in zip(phys_groups_ref, group_spans):
                            if cur_c > 0 and (cur_c + g_span) > cols:
                                cur_r += 1
                                cur_c = 0
                            lp = 0 if cur_c == 0 else 4
                            rp = 0 if (cur_c + g_span) >= cols else 4
                            tp = 0 if cur_r == 0 else 6
                            ge["frame"].grid(
                                row=cur_r,
                                column=cur_c,
                                columnspan=g_span,
                                sticky="nsew",
                                padx=(lp, rp),
                                pady=(tp, 0),
                            )

                            iw = ge["inner_wrap"]
                            tlist = ge["tiles"]
                            in_cols = max(1, min(len(tlist), g_span))
                            max_in_cfg = max(in_cols, ge["prev_in_cols"])
                            ge["prev_in_cols"] = in_cols
                            for ic_i in range(max_in_cfg):
                                iw.grid_columnconfigure(
                                    ic_i,
                                    weight=1 if ic_i < in_cols else 0,
                                    uniform=ge["inner_uniform"] if ic_i < in_cols else "",
                                )
                            in_rows = max(1, (len(tlist) + in_cols - 1) // in_cols)
                            max_in_r = max(in_rows, ge.get("prev_in_rows", 0))
                            ge["prev_in_rows"] = in_rows
                            for ir_i in range(max_in_r):
                                iw.grid_rowconfigure(ir_i, weight=1 if ir_i < in_rows else 0)
                            for tidx, tf in enumerate(tlist):
                                ir, ic = divmod(tidx, in_cols)
                                ilp = 0 if ic == 0 else 3
                                irp = 0 if ic == (in_cols - 1) else 3
                                itp = 0 if ir == 0 else 5
                                tf.grid(row=ir, column=ic, sticky="nsew", padx=(ilp, irp), pady=(itp, 0))

                            cur_c += g_span
                            if cur_c >= cols:
                                cur_r += 1
                                cur_c = 0

                    try:
                        df_w = int(df.winfo_width())
                    except Exception:
                        df_w = 0
                    _relayout_disk_groups(df_w if df_w > 40 else 720)
                    groups_wrap.bind("<Configure>", lambda e: _relayout_disk_groups(e.width), add="+")
                    tl["disks_mounts"] = new_mounts
                    tl["disks_sig"] = new_disks_sig

                if self.scroll_panel is not None and tl.get("disks_sig") is not None:
                    self.scroll_panel.preserve_scroll_during(_rebuild_disks)
                else:
                    _rebuild_disks()
            else:
                if tl.get("disk_arch_lbl") is not None and tl.get("last_disk_arch_txt") != arch_lbl_txt:
                    tl["disk_arch_lbl"].configure(text=arch_lbl_txt)
                    tl["last_disk_arch_txt"] = arch_lbl_txt
                for d in disks:
                    mount = d["mount"]
                    rinfo = disk_rows.get(mount)
                    if not rinfo:
                        continue
                    is_arch_drive = self._is_path_on_mount(cur_arch, mount)
                    raw_media = str(d.get("media") or "Disk")
                    badge_txt = f"[{_disp_media(raw_media)}]"
                    badge_col = "#00e5ff" if "SSD" in raw_media.upper() else "#ffcc00"
                    fs_txt = str(d.get("fs") or "").strip()
                    pct_val = min(100.0, max(0.0, float(d.get("percent") or 0.0)))
                    info_txt = tr(
                        "ui.settings.hw.disk_tile_info",
                        "Free: {free:.1f} {unit}\nTotal: {tot:.1f} {unit} ({pct:.0f}%)",
                        free=d["free_gb"],
                        tot=d["total_gb"],
                        pct=pct_val,
                        unit=unit_gb,
                    )

                    if rinfo["last_media"] != (badge_txt, badge_col):
                        rinfo["media_lbl"].configure(text=badge_txt, fg=badge_col)
                        rinfo["last_media"] = (badge_txt, badge_col)
                    if rinfo.get("last_fs") != fs_txt and rinfo.get("fs_lbl") is not None:
                        rinfo["fs_lbl"].configure(text=fs_txt)
                        rinfo["last_fs"] = fs_txt
                    if rinfo["last_info"] != info_txt:
                        rinfo["info_lbl"].configure(text=info_txt)
                        rinfo["last_info"] = info_txt
                    if rinfo.get("last_pct") != pct_val and rinfo.get("disk_pb") is not None:
                        rinfo["disk_pb"]["value"] = pct_val
                        rinfo["last_pct"] = pct_val
                    if rinfo["last_arch"] != is_arch_drive:
                        if not is_op_mode:
                            rinfo["btn"].configure(
                                text=(
                                    tr("ui.settings.hw.disk_btn_current", "★ Current archive")
                                    if is_arch_drive
                                    else tr("ui.settings.hw.disk_btn_choose", "📁 Choose folder")
                                ),
                                bg="#1e442c" if is_arch_drive else "#2e3142",
                                fg="#75e08b" if is_arch_drive else "#00e5ff",
                            )
                        if rinfo.get("tile") is not None:
                            rinfo["tile"].configure(
                                highlightbackground="#2d7a4d" if is_arch_drive else "#2e3244"
                            )
                        rinfo["last_arch"] = is_arch_drive
                for ge in phys_groups_ref:
                    has_arch = any(self._is_path_on_mount(cur_arch, gm) for gm in ge["mounts"])
                    p_col = "#2d7a4d" if has_arch else ("#3a435e" if ge["is_multi"] else "#2c3042")
                    try:
                        if str(ge["frame"].cget("highlightbackground")) != p_col:
                            ge["frame"].configure(highlightbackground=p_col)
                    except Exception:
                        pass
        except Exception:
            pass

    def _cancel_telemetry_timer(self):
        self._telemetry_poll_gen = int(getattr(self, "_telemetry_poll_gen", 0)) + 1
        self._telemetry_in_flight = False
        if self._telemetry_after_id is not None:
            try:
                self.win.after_cancel(self._telemetry_after_id)
            except Exception:
                pass
            self._telemetry_after_id = None

    def _start_async_caps_probe(self, force: bool = False):
        if self._caps_summary_lbl is not None:
            def _set_probing():
                try:
                    if self._caps_summary_lbl is not None and self._caps_summary_lbl.winfo_exists():
                        self._caps_summary_lbl.configure(
                            text=tr(
                                "ui.settings.hw.caps_scanning",
                                "Full scan of GPU, AI modes (CUDA/DirectML/OpenVINO), DLLs, and FFmpeg...",
                            ),
                            fg="#ffcc00",
                        )
                except Exception:
                    pass

            if self.scroll_panel is not None:
                self.scroll_panel.preserve_scroll_during(_set_probing)
            else:
                _set_probing()

        def _bg():
            need_force = bool(force)
            caps = None
            if not need_force:
                caps = self.hw_monitor.probe_acceleration_capabilities(force=False)
                try:
                    if isinstance(caps, dict):
                        cur_ort = get_installed_ort_package()
                        cur_cuda_ok = bool(check_cuda_libraries_status(self.cfg_mgr.base_dir, allow_network=False).get("ready"))
                        cached_cuda_ok = bool((caps.get("cuda_libraries") or {}).get("ready"))
                        if caps.get("ort_package") != cur_ort or cached_cuda_ok != cur_cuda_ok:
                            need_force = True
                except Exception:
                    pass
            if need_force:
                if hasattr(self.hw_monitor, "refresh_all"):
                    caps = self.hw_monitor.refresh_all(force=True)
                else:
                    caps = self.hw_monitor.probe_acceleration_capabilities(force=True)

            def _apply():
                if self._is_closing:
                    return
                self._last_caps = caps
                if isinstance(caps, dict) and caps.get("cuda_libraries"):
                    self._last_cuda_status = caps.get("cuda_libraries")
                if self._current_node_id == "hardware":
                    if need_force and self._telemetry_labels:
                        self._tick_telemetry()
                    if self._caps_container is not None:
                        self._render_caps_matrix(caps)
                    if force:
                        self._set_footer_status(
                            tr(
                                "ui.settings.hw.probe_updated",
                                "✔ Hardware, AI modes, CUDA, and FFmpeg check updated.",
                            ),
                            fg="#75e08b",
                        )

            self._ui_queue.put((_apply, ()))

        threading.Thread(target=_bg, daemon=True).start()

    def _render_hw_restart_bar(self, caps: dict):
        if self._hw_restart_bar is None or not self._hw_restart_bar.winfo_exists():
            return
        for ch in list(self._hw_restart_bar.winfo_children()):
            ch.destroy()

        restart_req = bool(caps.get("ort_restart_required"))
        if not restart_req:
            try:
                self._hw_restart_bar.pack_forget()
            except Exception:
                pass
            return

        ort_pkg = caps.get("ort_package") or "GPU"
        ort_loaded = caps.get("ort_loaded_package") or "onnxruntime"
        msg = tr(
            "ui.settings.hw.restart_bar_msg",
            "⚠ '{pkg}' is installed on disk, but the previous module '{loaded}' is still active in memory.\nRestart the application to enable the new GPU acceleration ({pkg}).",
            pkg=ort_pkg,
            loaded=ort_loaded,
        )
        if self.on_restart_app_cb is not None:
            tk.Button(
                self._hw_restart_bar, text=tr("ui.settings.hw.btn_restart_app", "♻ Restart Application"),
                command=self._request_app_restart,
                bg="#d97706", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                padx=10, pady=5, cursor="hand2"
            ).pack(side=tk.RIGHT, padx=(8, 0))
        lbl = tk.Label(
            self._hw_restart_bar, text=msg, fg="#ffe082", bg="#3b2814",
            font=("Segoe UI", 8, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=340
        )
        lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._bind_auto_wrap(lbl, initial=340, min_wrap=180)

        try:
            pack_kw = {"fill": tk.X, "pady": (0, 8)}
            if (
                self._hw_auto_box is not None
                and self._hw_auto_box.winfo_exists()
                and self._hw_auto_box.winfo_manager() == "pack"
            ):
                pack_kw["before"] = self._hw_auto_box
            elif self._caps_container is not None and self._caps_container.winfo_exists():
                pack_kw["before"] = self._caps_container
            self._hw_restart_bar.pack(**pack_kw)
        except Exception:
            pass

    def _render_hw_auto_box(self):
        if self._hw_auto_box is None or not self._hw_auto_box.winfo_exists():
            return

        def _rebuild_box():
            if self._hw_auto_box is None or not self._hw_auto_box.winfo_exists():
                return
            for ch in list(self._hw_auto_box.winfo_children()):
                ch.destroy()

            note = self._hw_auto_note
            if not isinstance(note, dict):
                try:
                    self._hw_auto_box.pack_forget()
                except Exception:
                    pass
                return

            pending_save = bool(note.get("pending_save"))
            restart_req = bool(note.get("restart_required"))
            if restart_req:
                box_bg, border_col, title_col = "#332814", "#ffcc00", "#ffe082"
            elif pending_save:
                box_bg, border_col, title_col = "#172a23", "#75e08b", "#75e08b"
            elif note.get("is_gpu_ready"):
                box_bg, border_col, title_col = "#16262f", "#00e5ff", "#9ee8ff"
            else:
                box_bg, border_col, title_col = "#222432", "#ffcc00", "#ffe082"

            panel = tk.Frame(
                self._hw_auto_box, bg=box_bg, padx=10, pady=8,
                highlightthickness=1, highlightbackground=border_col
            )
            panel.pack(fill=tk.X)

            hl = tk.Label(
                panel, text=note.get("headline", ""), fg=title_col, bg=box_bg,
                font=("Segoe UI", 9, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=420
            )
            hl.pack(fill=tk.X, pady=(0, 4))
            self._bind_auto_wrap(hl, initial=420, min_wrap=200)

            lines = note.get("lines") or []
            if lines:
                body_lbl = tk.Label(
                    panel, text="\n".join(lines), fg="#e2e6f3", bg=box_bg,
                    font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=420
                )
                body_lbl.pack(fill=tk.X)
                self._bind_auto_wrap(body_lbl, initial=420, min_wrap=200)

            extra = note.get("extra_note") or ""
            if extra:
                ex_lbl = tk.Label(
                    panel, text=extra, fg="#9ee8ff" if not restart_req else "#ffcc00", bg=box_bg,
                    font=("Segoe UI", 8, "bold" if restart_req else "normal"),
                    anchor=tk.W, justify=tk.LEFT, wraplength=420
                )
                ex_lbl.pack(fill=tk.X, pady=(4, 0))
                self._bind_auto_wrap(ex_lbl, initial=420, min_wrap=200)

            if pending_save or (restart_req and self.on_restart_app_cb is not None):
                act = tk.Frame(panel, bg=box_bg)
                act.pack(fill=tk.X, pady=(6, 0))
                if pending_save:
                    tk.Button(
                        act, text=tr("ui.settings.hw.btn_apply_auto", "💾 Apply selected settings"),
                        command=self._apply_changes,
                        bg="#007acc", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                        padx=10, pady=4, cursor="hand2"
                    ).pack(side=tk.LEFT, padx=(0, 8))
                if restart_req and self.on_restart_app_cb is not None:
                    tk.Button(
                        act, text=tr("ui.settings.hw.btn_save_restart", "♻ Save & Restart Now"),
                        command=self._request_app_restart,
                        bg="#d97706", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                        padx=10, pady=4, cursor="hand2"
                    ).pack(side=tk.LEFT, padx=(0, 8))
                if pending_save:
                    hint_lbl = tk.Label(
                        panel, text=tr("ui.settings.hw.auto_hint", "Fields below are already filled — just click 'Apply'."),
                        fg="#b8c0d4", bg=box_bg, font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=420
                    )
                    hint_lbl.pack(fill=tk.X, pady=(4, 0))
                    self._bind_auto_wrap(hint_lbl, initial=420, min_wrap=200)

            pack_kw = {"fill": tk.X, "pady": (0, 8)}
            if self._caps_container is not None and self._caps_container.winfo_exists():
                pack_kw["before"] = self._caps_container
            self._hw_auto_box.pack(**pack_kw)

        if self.scroll_panel is not None:
            self.scroll_panel.preserve_scroll_during(_rebuild_box)
        else:
            _rebuild_box()

    def _render_caps_matrix(self, caps: dict):
        if self._caps_container is None or not isinstance(caps, dict):
            return

        def _rebuild():
            if self._caps_container is None or not self._caps_container.winfo_exists():
                return
            bg = str(self._caps_container.cget("bg"))
            for ch in list(self._caps_container.winfo_children()):
                ch.destroy()
            self._mode_tile_widgets = {}
            self._mode_tiles_frame = None
            self._mode_detail_frame = None
            self._mode_setup_pb = None
            self._mode_setup_lbl = None
            self._hw_details_frame = None

            eff_caps = dict(caps)
            if isinstance(self._last_cuda_status, dict) and not eff_caps.get("cuda_libraries"):
                eff_caps["cuda_libraries"] = self._last_cuda_status

            assessment = assess_ai_modes(self.cfg_mgr.base_dir, caps=eff_caps)
            modes = assessment.get("modes") or {}
            best_mode = str(assessment.get("best_mode") or "cpu")
            eff_auto = str(assessment.get("effective_auto_mode") or "cpu")

            hw_draft = (self.draft or {}).get("hardware") or {}
            active_backend = str(hw_draft.get("ai_backend", "cpu")).strip().lower()
            if active_backend not in modes:
                active_backend = "cpu"
            if self._inspected_ai_mode not in modes:
                self._inspected_ai_mode = active_backend
            inspected = self._inspected_ai_mode

            saved_backend = str((((self.cfg_mgr.get_snapshot() or {}).get("hardware")) or {}).get("ai_backend", "cpu")).strip().lower()

            if self._caps_summary_lbl is not None and self._caps_summary_lbl.winfo_exists():
                is_restart = bool(assessment.get("ort_restart_required"))
                best_m = modes.get(best_mode) or {}
                act_m = modes.get(active_backend) or {}
                sum_fg = (
                    "#ffcc00"
                    if is_restart
                    else ("#75e08b" if act_m.get("state") == "ready" else "#00e5ff")
                )
                best_tag = (
                    f"🏆 {best_m.get('title', best_mode.upper())}"
                    if best_mode != "cpu"
                    else tr("ui.settings.hw.best_tag_cpu", "🖥 {title} (no GPU)", title=best_m.get("title", "CPU"))
                )
                self._caps_summary_lbl.configure(
                    text=tr(
                        "ui.settings.hw.caps_summary",
                        "ORT Package: {ort}  |  Selected: {sel}  |  Best for this PC: {best}",
                        ort=assessment.get("ort_package"),
                        sel=act_m.get("short_title", active_backend.upper()),
                        best=best_tag,
                    ),
                    fg=sum_fg,
                )

            self._render_hw_restart_bar(eff_caps)

            # 1. Плитки всіх режимів роботи AI в 1 горизонтальний ряд (швидкість + підтримка + +/-)
            tiles_frame = tk.Frame(self._caps_container, bg=bg)
            tiles_frame.pack(fill=tk.X, pady=(2, 8))
            self._mode_tiles_frame = tiles_frame

            mode_order = ("auto", "cuda", "directml", "openvino", "cpu")
            for idx, m_key in enumerate(mode_order):
                tiles_frame.grid_columnconfigure(idx, weight=1, uniform="ai_mode_tile")
                m_info = modes.get(m_key) or {}
                hw_ok = bool(m_info.get("hw_supported"))
                is_best = bool(m_info.get("is_best"))
                is_inspected = (m_key == inspected)
                is_active = (m_key == active_backend)
                sup_lvl = str(m_info.get("support_level") or ("none" if not hw_ok else "partial"))
                s_rank = m_info.get("speed_rank")

                top_txt = str(m_info.get("speed_tile") or "")
                badge_txt = str(m_info.get("support_badge") or "")
                hint_txt = str(m_info.get("tile_hint") or "")

                if not hw_ok:
                    t_bg = "#251c24" if is_inspected else "#171820"
                    t_border = "#00e5ff" if is_inspected else "#462930"
                    accent_col = "#7a333c"
                    top_col = "#ff8a8a"
                    title_col = "#8b92a8"
                    badge_col = "#ff7b7b"
                    hint_col = "#7f869c"
                else:
                    if is_inspected:
                        t_bg = "#192a3b"
                        t_border = "#00e5ff"
                    elif is_active:
                        t_bg = "#1b2532"
                        t_border = "#0099b8"
                    elif sup_lvl == "full":
                        t_bg = "#202331"
                        t_border = "#2d7a4d" if (m_key != "cpu" or is_best) else "#2c4c3f"
                    else:
                        t_bg = "#202331"
                        t_border = "#8a6d1f"

                    if is_active:
                        accent_col = "#00e5ff"
                    elif is_best and m_key != "cpu":
                        accent_col = "#ffd54f"
                    elif sup_lvl == "full":
                        accent_col = "#75e08b" if (m_key != "cpu" or best_mode == "cpu") else "#4e8a6b"
                    else:
                        accent_col = "#d49a1a"

                    title_col = "#ffffff"
                    if is_best and m_key != "cpu":
                        top_col = "#ffd54f"
                    elif m_key == "auto":
                        top_col = "#ffcc00" if sup_lvl == "partial" else ("#ffe082" if sup_lvl == "restart" else "#9ee8ff")
                    elif s_rank == 2:
                        top_col = "#9ee8ff"
                    elif s_rank == 3:
                        top_col = "#a8c7fa"
                    else:
                        top_col = "#9fb3c8"

                    if sup_lvl == "full":
                        badge_col = "#75e08b" if (m_key != "cpu" or best_mode == "cpu") else "#6bc481"
                    else:
                        badge_col = "#ffcc00"

                    hint_col = "#aeb8cc" if hw_ok else "#7f869c"

                tile = tk.Frame(
                    tiles_frame,
                    bg=t_bg,
                    highlightthickness=2,
                    highlightbackground=t_border,
                    cursor="hand2",
                )
                tile.grid(
                    row=0,
                    column=idx,
                    sticky="nsew",
                    padx=(0 if idx == 0 else 3, 0 if idx == (len(mode_order) - 1) else 3),
                )
                tk.Frame(tile, bg=accent_col, height=3).pack(fill=tk.X)
                inner = tk.Frame(tile, bg=t_bg, padx=4, pady=5)
                inner.pack(fill=tk.BOTH, expand=True)

                top_lbl = tk.Label(
                    inner, text="", fg=top_col, bg=t_bg,
                    font=("Segoe UI", 7, "bold"), width=1, anchor=tk.CENTER
                )
                top_lbl.pack(fill=tk.X)
                bind_single_line_ellipsis(top_lbl, full_text=top_txt, pad=4, min_px=40, initial_px=125)

                name_text = str(m_info.get("short_title", m_key.upper()))
                if is_active and hw_ok:
                    name_text = f"● {name_text}"
                name_lbl = tk.Label(
                    inner, text="", fg=title_col, bg=t_bg,
                    font=("Segoe UI", 9, "bold"), width=1, anchor=tk.CENTER
                )
                name_lbl.pack(fill=tk.X, pady=(3, 2))
                bind_single_line_ellipsis(name_lbl, full_text=name_text, pad=4, min_px=40, initial_px=125)

                st_lbl = tk.Label(
                    inner, text="", fg=badge_col, bg=t_bg,
                    font=("Segoe UI", 8, "bold"), width=1, anchor=tk.CENTER
                )
                st_lbl.pack(fill=tk.X)
                bind_single_line_ellipsis(st_lbl, full_text=badge_txt, pad=4, min_px=40, initial_px=125)

                hint_lbl = tk.Label(
                    inner, text="", fg=hint_col, bg=t_bg,
                    font=("Segoe UI", 7), width=1, anchor=tk.CENTER
                )
                hint_lbl.pack(fill=tk.X, pady=(3, 0))
                bind_single_line_ellipsis(hint_lbl, full_text=hint_txt, pad=4, min_px=40, initial_px=125)

                tile_full_tip = "\n".join(x for x in (name_text, top_txt, badge_txt, hint_txt) if x)
                for tw in (tile, inner, top_lbl, name_lbl, st_lbl, hint_lbl):
                    bind_hover_tooltip(
                        tw,
                        tile_full_tip,
                        only_when_truncated=True,
                        truncate_sources=(top_lbl, name_lbl, st_lbl, hint_lbl),
                    )

                self._bind_tile_click(
                    tile,
                    lambda mk=m_key: self._select_ai_mode(mk, auto_install=(mk == "cuda"), prompt_confirm=True),
                )
                self._mode_tile_widgets[m_key] = tile

            # 2. Фокусована панель деталей ТІЛЬКИ для вибраного режиму (швидкість, підтримка, плюси/мінуси, кроки)
            sel_info = modes.get(inspected) or modes.get("cpu") or {}
            sel_state = str(sel_info.get("state") or "unavailable")
            sel_hw_ok = bool(sel_info.get("hw_supported"))
            sel_plan = sel_info.get("install_plan") or {}
            det_bg = "#19202b"
            det_border = (
                "#2d7a4d"
                if sel_state == "ready"
                else ("#a67c00" if sel_state in ("needs_setup", "restart_required") else "#7a333c")
            )
            det = tk.Frame(
                self._caps_container,
                bg=det_bg,
                padx=12,
                pady=10,
                highlightthickness=1,
                highlightbackground=det_border,
            )
            det.pack(fill=tk.X, pady=(0, 8))
            self._mode_detail_frame = det

            hdr_det = tk.Frame(det, bg=det_bg)
            hdr_det.pack(fill=tk.X, pady=(0, 4))
            tag_suffix = ""
            if sel_info.get("speed_tile"):
                tag_suffix += f"  •  {sel_info['speed_tile']}"
            if inspected == active_backend and sel_hw_ok:
                tag_suffix += tr("ui.settings.hw.tag_active_draft", "  •  ● Active in draft")
            elif not sel_hw_ok:
                tag_suffix += tr("ui.settings.hw.tag_preview_unavail", "  •  Preview (not supported)")
            hdr_lbl = tk.Label(
                hdr_det,
                text=f"{sel_info.get('short_title', inspected.upper())} — {sel_info.get('title', '')}{tag_suffix}",
                fg="#ffffff", bg=det_bg, font=("Segoe UI", 9, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=440
            )
            hdr_lbl.pack(fill=tk.X)
            self._bind_auto_wrap(hdr_lbl, initial=440, min_wrap=200)

            meta_box = tk.Frame(det, bg="#1d2433", padx=8, pady=5)
            meta_box.pack(fill=tk.X, pady=(0, 6))
            spd_txt = str(sel_info.get("speed_detail") or "")
            sup_txt = str(sel_info.get("support_label") or sel_info.get("headline") or "")
            spd_col = "#ffd54f" if sel_info.get("is_best") and sel_info.get("id") != "cpu" else ("#9ee8ff" if sel_hw_ok else "#ff9898")
            sup_col = "#75e08b" if sel_state == "ready" else ("#ffcc00" if sel_hw_ok else "#ff8a8a")

            spd_lbl = tk.Label(
                meta_box, text=tr("ui.settings.hw.det_speed", "⚡ Speed: {text}", text=spd_txt),
                fg=spd_col, bg="#1d2433", font=("Segoe UI", 8, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=420
            )
            spd_lbl.pack(fill=tk.X)
            self._bind_auto_wrap(spd_lbl, initial=420, min_wrap=180, pad=16)

            sup_lbl = tk.Label(
                meta_box, text=tr("ui.settings.hw.det_support", "🛡 Support: {text}", text=sup_txt),
                fg=sup_col, bg="#1d2433", font=("Segoe UI", 8, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=420
            )
            sup_lbl.pack(fill=tk.X, pady=(2, 0))
            self._bind_auto_wrap(sup_lbl, initial=420, min_wrap=180, pad=16)

            pros_list = [str(p).strip() for p in (sel_info.get("pros") or []) if str(p).strip()]
            cons_list = [str(c).strip() for c in (sel_info.get("cons") or []) if str(c).strip()]
            if pros_list:
                pros_box = tk.Frame(det, bg="#162620", padx=8, pady=5, highlightthickness=1, highlightbackground="#29523f")
                pros_box.pack(fill=tk.X, pady=(0, 4))
                pros_hdr = tk.Label(
                    pros_box, text=tr("ui.settings.hw.det_pros", "➕ Pros:"), fg="#75e08b", bg="#162620",
                    font=("Segoe UI", 8, "bold"), anchor=tk.W
                )
                pros_hdr.pack(fill=tk.X)
                pros_body = tk.Label(
                    pros_box,
                    text="\n".join(f"  + {p}" for p in pros_list),
                    fg="#c8f2d1", bg="#162620", font=("Segoe UI", 8),
                    anchor=tk.W, justify=tk.LEFT, wraplength=420,
                )
                pros_body.pack(fill=tk.X)
                self._bind_auto_wrap(pros_body, initial=420, min_wrap=180, pad=16)

            if cons_list:
                cons_bg = "#281f1b" if sel_hw_ok else "#2a1a20"
                cons_bd = "#5c3f2e" if sel_hw_ok else "#6b2d38"
                cons_hdr_col = "#ffcc80" if sel_hw_ok else "#ff8a8a"
                cons_body_col = "#f3d5b5" if sel_hw_ok else "#ffb8b8"
                cons_box = tk.Frame(det, bg=cons_bg, padx=8, pady=5, highlightthickness=1, highlightbackground=cons_bd)
                cons_box.pack(fill=tk.X, pady=(0, 6))
                cons_hdr = tk.Label(
                    cons_box, text=tr("ui.settings.hw.det_cons", "➖ Cons / limitations:"), fg=cons_hdr_col, bg=cons_bg,
                    font=("Segoe UI", 8, "bold"), anchor=tk.W
                )
                cons_hdr.pack(fill=tk.X)
                cons_body = tk.Label(
                    cons_box,
                    text="\n".join(f"  − {c}" for c in cons_list),
                    fg=cons_body_col, bg=cons_bg, font=("Segoe UI", 8),
                    anchor=tk.W, justify=tk.LEFT, wraplength=420,
                )
                cons_body.pack(fill=tk.X)
                self._bind_auto_wrap(cons_body, initial=420, min_wrap=180, pad=16)

            hl_col = "#75e08b" if sel_state == "ready" else ("#ffcc00" if sel_hw_ok else "#ff9898")
            hl_lbl = tk.Label(
                det,
                text=sel_info.get("headline", ""),
                fg=hl_col, bg=det_bg, font=("Segoe UI", 8, "bold"), anchor=tk.W, justify=tk.LEFT, wraplength=440
            )
            hl_lbl.pack(fill=tk.X, pady=(0, 5))
            self._bind_auto_wrap(hl_lbl, initial=440, min_wrap=200)

            for step in (sel_info.get("steps") or []):
                step_done = bool(step.get("done"))
                step_kind = str(step.get("kind") or "")
                if step_done:
                    s_mark, s_col = "✔", "#75e08b"
                elif step_kind in ("ort", "cuda_dll", "restart", "info"):
                    s_mark, s_col = "⚙" if step_kind in ("ort", "cuda_dll") else "⚠", "#ffcc00"
                else:
                    s_mark, s_col = "✖", "#ff6666"

                s_row = tk.Frame(det, bg="#212836", padx=8, pady=4)
                s_row.pack(fill=tk.X, pady=2)
                step_text = f"{s_mark} {step.get('label', '')}"
                if step.get("detail"):
                    step_text += f"\n   {step['detail']}"
                s_lbl = tk.Label(
                    s_row,
                    text=step_text,
                    fg=s_col if not step_done else "#d8e0ef",
                    bg="#212836",
                    font=("Segoe UI", 8, "bold" if not step_done else "normal"),
                    anchor=tk.W,
                    justify=tk.LEFT,
                    wraplength=420,
                )
                s_lbl.pack(fill=tk.X)
                self._bind_auto_wrap(s_lbl, initial=420, min_wrap=180, pad=16)

            busy = bool(self._ort_installing or self._cuda_downloading or self._autosetup_running)
            btn_state = tk.DISABLED if busy else tk.NORMAL
            act_buttons = []
            act_row = tk.Frame(det, bg=det_bg)

            if sel_plan.get("can_install"):
                act_buttons.append(
                    tk.Button(
                        act_row,
                        text=sel_plan.get("action_label") or tr("ui.settings.hw.btn_install", "⬇ Install"),
                        state=btn_state,
                        command=lambda mk=inspected: self._start_mode_setup_async(mk),
                        bg="#1f4d3a", fg="#75e08b", relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"), padx=10, pady=5, cursor="hand2"
                    )
                )
            if sel_plan.get("needs_restart") and self.on_restart_app_cb is not None:
                act_buttons.append(
                    tk.Button(
                        act_row,
                        text=tr("ui.settings.hw.btn_restart_short", "♻ Restart"),
                        command=self._request_app_restart,
                        bg="#d97706", fg="#ffffff", relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"), padx=10, pady=5, cursor="hand2"
                    )
                )
            if inspected == "cuda" and sel_hw_ok:
                act_buttons.append(
                    tk.Button(
                        act_row,
                        text="📂 cuda/",
                        command=self._open_cuda_folder,
                        bg="#2f3346", fg="#00e5ff", relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"), padx=9, pady=5, cursor="hand2"
                    )
                )
            if sel_hw_ok and (active_backend != saved_backend):
                act_buttons.append(
                    tk.Button(
                        act_row,
                        text=tr("ui.settings.hw.btn_apply_short", "💾 Apply"),
                        command=self._apply_changes,
                        bg="#007acc", fg="#ffffff", relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"), padx=10, pady=5, cursor="hand2"
                    )
                )

            if act_buttons:
                act_row.pack(fill=tk.X, pady=(6, 0))
                self._layout_button_row(act_row, act_buttons)
            else:
                act_row.destroy()

            if assessment.get("frozen") and sel_plan.get("need_ort_pkg"):
                frz_lbl = tk.Label(
                    det,
                    text=tr(
                        "ui.settings.hw.frozen_ort_note",
                        "ℹ In compiled EXE builds, switching ONNX Runtime is done via 1_SETUP.bat.",
                    ),
                    fg="#ffcc00", bg=det_bg, font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=420
                )
                frz_lbl.pack(fill=tk.X, pady=(5, 0))
                self._bind_auto_wrap(frz_lbl, initial=420, min_wrap=180)

            st_box_info = self._mode_setup_status if isinstance(self._mode_setup_status, dict) and self._mode_setup_status.get("mode") == inspected else None
            if st_box_info is not None:
                prog_box = tk.Frame(det, bg=det_bg)
                prog_box.pack(fill=tk.X, pady=(6, 0))
                pb = ttk.Progressbar(prog_box, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
                pb.pack(fill=tk.X, pady=(0, 3))
                pb["value"] = max(0, min(100, int(st_box_info.get("pct") or 0)))
                self._mode_setup_pb = pb
                s_res_lbl = tk.Label(
                    prog_box,
                    text=str(st_box_info.get("text") or ""),
                    fg=str(st_box_info.get("color") or "#9ba3b8"),
                    bg=det_bg,
                    font=("Segoe UI", 8),
                    anchor=tk.W,
                    justify=tk.LEFT,
                    wraplength=420,
                )
                s_res_lbl.pack(fill=tk.X)
                self._bind_auto_wrap(s_res_lbl, initial=420, min_wrap=180)
                self._mode_setup_lbl = s_res_lbl

            # 3. Компактний підсумок відеоприскорення FFmpeg/OpenCL + згорнута за замовчуванням діагностика
            rec = eff_caps.get("recommendations") or {}
            vid_encs = eff_caps.get("video_encoders") or {}
            hw_enc_keys = [
                ek for ek, einfo in vid_encs.items()
                if ek not in ("copy", "libx264") and bool((einfo or {}).get("supported"))
            ]
            has_hw_vid_enc = bool(hw_enc_keys)
            hw_gpus = ((eff_caps.get("hardware_flags") or {}).get("gpus")) or []
            hw_dec = ", ".join(eff_caps.get("hw_decoders") or []) or "cpu"
            yes_txt = tr("ui.common.yes", "Yes")
            no_txt = tr("ui.common.no", "No")
            ocl = eff_caps.get("opencv_opencl") or {}
            ocl_s = f"{yes_txt} ({ocl.get('device', '')})" if ocl.get("supported") else no_txt

            if has_hw_vid_enc:
                vid_acc_txt = tr("ui.settings.hw.vid_acc_gpu", "✔ GPU ({encs})", encs=", ".join(hw_enc_keys))
                bar_fg = "#b8c0d4"
            else:
                vid_acc_txt = tr(
                    "ui.settings.hw.vid_acc_cpu",
                    "✖ GPU codec unsupported (CPU {enc} / RTSP copy)",
                    enc=rec.get("video_encoder", "libx264"),
                )
                bar_fg = "#ffcc80"

            summary_bar = tk.Frame(self._caps_container, bg="#222432", padx=8, pady=5)
            summary_bar.pack(fill=tk.X)

            tog_txt = (
                tr("ui.settings.hw.btn_hide_details", "▾ Hide")
                if self._hw_details_expanded
                else tr("ui.settings.hw.btn_more_details", "▸ Details")
            )
            tk.Button(
                summary_bar,
                text=tog_txt,
                command=self._toggle_hw_details,
                bg="#2f3346", fg="#9ee8ff", relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"), padx=8, pady=2, cursor="hand2"
            ).pack(side=tk.RIGHT, padx=(8, 0))

            foot_summary = tk.Label(
                summary_bar,
                text=tr(
                    "ui.settings.hw.foot_summary",
                    "Video acceleration: {vid}  |  Decode: {dec}  |  OpenCV OpenCL: {ocl}",
                    vid=vid_acc_txt,
                    dec=hw_dec,
                    ocl=ocl_s,
                ),
                fg=bar_fg, bg="#222432", font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=320
            )
            foot_summary.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._bind_auto_wrap(foot_summary, initial=320, min_wrap=140, pad=12)

            if self._hw_details_expanded:
                det_box = tk.Frame(self._caps_container, bg="#1d202c", padx=8, pady=6, highlightthickness=1, highlightbackground="#2b2e3d")
                det_box.pack(fill=tk.X, pady=(4, 0))
                self._hw_details_frame = det_box

                if not has_hw_vid_enc:
                    no_vid_msg = (
                        tr(
                            "ui.settings.hw.no_vid_nogpu",
                            "ℹ No GPU detected: hardware GPU video encoding (NVENC / QSV / AMF) is unavailable — recording uses CPU (libx264) or direct stream copy (RTSP copy). See codec reasons below:",
                        )
                        if not hw_gpus
                        else tr(
                            "ui.settings.hw.no_vid_fail",
                            "ℹ No hardware GPU video codec (NVENC / QSV / AMF) passed testing — recording uses CPU (libx264) or direct RTSP (copy). See reasons below:",
                        )
                    )
                    no_vid_box = tk.Frame(det_box, bg="#2c231c", padx=8, pady=5, highlightthickness=1, highlightbackground="#a67c00")
                    no_vid_box.pack(fill=tk.X, pady=(0, 6))
                    no_vid_lbl = tk.Label(
                        no_vid_box, text=no_vid_msg, fg="#ffd08a", bg="#2c231c",
                        font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=420
                    )
                    no_vid_lbl.pack(fill=tk.X)
                    self._bind_auto_wrap(no_vid_lbl, initial=420, min_wrap=180, pad=16)

                tk.Label(
                    det_box,
                    text=tr("ui.settings.hw.ffmpeg_enc_hdr", "FFmpeg Video Encoding (for archive recording):"),
                    fg="#c8d0e4", bg="#1d202c", font=("Segoe UI", 8, "bold"), anchor=tk.W
                ).pack(fill=tk.X, pady=(0, 3))
                for key, info in (eff_caps.get("video_encoders") or {}).items():
                    r = tk.Frame(det_box, bg="#222432", padx=6, pady=2)
                    r.pack(fill=tk.X, pady=1)
                    sup = bool(info.get("supported"))
                    mk = "✔" if sup else "✖"
                    col = "#75e08b" if sup else "#888c9e"
                    tk.Label(r, text=f"{mk} {info.get('label', key)}", fg="#ffffff", bg="#222432", font=("Segoe UI", 8, "bold"), width=30, anchor=tk.W).pack(side=tk.LEFT)
                    tk.Label(r, text=str(info.get("status", "")), fg=col, bg="#222432", font=("Segoe UI", 8, "bold"), width=18, anchor=tk.W).pack(side=tk.LEFT)
                    rsn = tk.Label(r, text=str(info.get("reason", "")), fg="#9ba3b8", bg="#222432", font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=140)
                    rsn.pack(side=tk.LEFT, fill=tk.X, expand=True)
                    self._bind_auto_wrap(rsn, initial=140, min_wrap=80)

                cuda_cv = eff_caps.get("opencv_cuda") or {}
                cv_cuda_s = f"{yes_txt} ({cuda_cv.get('count', 0)})" if cuda_cv.get("supported") else no_txt
                info_l = tk.Label(
                    det_box,
                    text=tr(
                        "ui.settings.hw.opencv_info",
                        "OpenCV CUDA: {cv_cuda}  |  UI renderer: {renderer}",
                        cv_cuda=cv_cuda_s,
                        renderer=eff_caps.get("ui_renderer", ""),
                    ),
                    fg="#9ba3b8", bg="#1d202c", font=("Segoe UI", 8), anchor=tk.W, justify=tk.LEFT, wraplength=420
                )
                info_l.pack(fill=tk.X, pady=(4, 6))
                self._bind_auto_wrap(info_l, initial=420, min_wrap=180)

                cst = eff_caps.get("cuda_libraries") or self._last_cuda_status
                if isinstance(cst, dict):
                    tk.Label(
                        det_box,
                        text=tr(
                            "ui.settings.hw.cuda_libs_hdr",
                            "CUDA {maj}.x / cuDNN 9 status (folder {dir}):",
                            maj=cst.get("cuda_major", "13"),
                            dir=get_cuda_dir(self.cfg_mgr.base_dir),
                        ),
                        fg="#c8d0e4", bg="#1d202c", font=("Segoe UI", 8, "bold"), anchor=tk.W, wraplength=420, justify=tk.LEFT
                    ).pack(fill=tk.X, pady=(0, 3))
                    for comp in (cst.get("components") or []):
                        cr = tk.Frame(det_box, bg="#222432", padx=6, pady=2)
                        cr.pack(fill=tk.X, pady=1)
                        src = comp.get("source", "missing")
                        s_col = "#75e08b" if src in ("local_cuda", "mixed") else ("#9ee8ff" if src in ("site_packages", "system") else ("#ffcc00" if src == "partial" else ("#ff6666" if comp.get("required") else "#888c9e")))
                        if src == "local_cuda":
                            s_txt = "✔ cuda/"
                        elif src == "mixed":
                            s_txt = tr("ui.settings.hw.cuda_src_mixed", "✔ cuda/+system")
                        elif src == "site_packages":
                            s_txt = "✔ site-packages"
                        elif src == "system":
                            s_txt = tr("ui.settings.hw.cuda_src_system", "✔ system")
                        elif src == "missing" and not comp.get("required"):
                            s_txt = tr("ui.settings.hw.cuda_src_optional", "— optional")
                        elif src == "partial":
                            s_txt = tr("ui.settings.hw.cuda_src_partial", "⚠ partial")
                        elif src == "missing":
                            s_txt = tr("ui.settings.hw.cuda_src_missing", "✖ missing")
                        else:
                            s_txt = f"✔ {src}"
                        tk.Label(cr, text=str(comp.get("label", comp.get("key", ""))), fg="#ffffff", bg="#222432", font=("Segoe UI", 8, "bold"), width=28, anchor=tk.W).pack(side=tk.LEFT)
                        tk.Label(cr, text=s_txt, fg=s_col, bg="#222432", font=("Segoe UI", 8, "bold"), width=18, anchor=tk.W).pack(side=tk.LEFT)
                        dl_txt = (
                            tr("ui.settings.hw.cuda_dll_count", "DLL: {n} file(s)", n=len(comp.get("found_paths") or []))
                            if src not in ("missing", "partial")
                            else f"{comp.get('pypi')}"
                        )
                        tk.Label(cr, text=dl_txt, fg="#9ba3b8", bg="#222432", font=("Segoe UI", 8), anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

                    if (modes.get("cuda") or {}).get("hw_supported") and not cst.get("all_required_in_local"):
                        port_row = tk.Frame(det_box, bg="#1d202c")
                        port_row.pack(fill=tk.X, pady=(6, 0))
                        tk.Button(
                            port_row,
                            text=tr("ui.settings.hw.btn_collect_cuda", "📦 Collect all CUDA DLLs into cuda/ folder"),
                            state=btn_state,
                            command=lambda: self._start_mode_setup_async("cuda", force_local_cuda=True),
                            bg="#233b56", fg="#00e5ff", relief=tk.FLAT,
                            font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2"
                        ).pack(side=tk.LEFT)

        if self.scroll_panel is not None:
            self.scroll_panel.preserve_scroll_during(_rebuild)
        else:
            _rebuild()

