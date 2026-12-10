import copy
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from scripts.core.i18n import tr
from scripts.core.hardware_info import (
    build_full_autosetup_plan,
    run_full_autosetup,
)
from scripts.ui.helpers import (
    ScrollableFrame,
    format_geometry_str,
)
from scripts.ui.settings.common import (
    _clamp_int,
    _clamp_float,
)


class AutosetupDialogMixin:
    @staticmethod
    def _format_autosetup_plan_text(plan: dict, current_cfg: dict) -> str:
        lm = plan.get("live_metrics") or {}
        cpu = lm.get("cpu") or {}
        ram = lm.get("ram") or {}
        gpus = lm.get("gpus") or []

        unit_gb = tr("ui.unit.gb", "GB")
        unit_mb = tr("ui.unit.mb", "MB")

        lines = []
        lines.append(tr("ui.settings.autosetup.plan.sec1", "=== 1. HARDWARE PLATFORM ==="))
        cores_s = tr(
            "ui.settings.hw.cpu_cores_both",
            "{phys}c / {logi}t",
            phys=cpu.get("physical_cores", "?"),
            logi=cpu.get("logical_threads", "?"),
        )
        lines.append(f"  • CPU: {cpu.get('name', '—')} ({cores_s})")
        if ram.get("total_gb"):
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.ram_line",
                    "  • RAM: {tot:.1f} {unit} (free {free:.1f} {unit})",
                    tot=ram.get("total_gb", 0),
                    free=ram.get("free_gb", 0),
                    unit=unit_gb,
                )
            )
        if gpus:
            for g in gpus:
                vram_s = (
                    f", VRAM {g['vram_total_mb']:.0f} {unit_mb}"
                    if g.get("vram_total_mb")
                    else ""
                )
                lines.append(f"  • GPU: [{g.get('vendor', '?')}] {g.get('name', '?')}{vram_s}")
        else:
            lines.append(tr("ui.settings.autosetup.plan.gpu_none", "  • GPU: discrete GPU not detected (CPU mode)"))

        lines.append("")
        lines.append(tr("ui.settings.autosetup.plan.sec2", "=== 2. PYTHON LIBRARIES & ONNX RUNTIME ==="))
        missing_pkgs = plan.get("missing_packages") or []
        if missing_pkgs:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.pip_install",
                    "  ⬇ Will install via pip: {pkgs}",
                    pkgs=", ".join(missing_pkgs),
                )
            )
        else:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.pip_ok",
                    "  ✔ All base libraries and module dependencies are already installed.",
                )
            )

        cur_ort = plan.get("cur_ort") or tr("hw.ort_not_installed", "not installed")
        target_ort = plan.get("target_ort") or "onnxruntime"
        ort_reason = plan.get("ort_reason") or ""
        if plan.get("need_ort_switch"):
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.ort_switch",
                    "  ⬇ Switch ONNX Runtime: '{cur}' → '{target}'",
                    cur=cur_ort,
                    target=target_ort,
                )
            )
            if ort_reason:
                lines.append(
                    tr("ui.settings.autosetup.plan.ort_reason", "    Reason: {reason}", reason=ort_reason)
                )
        else:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.ort_ok",
                    "  ✔ Optimal ONNX Runtime ('{target}') is already installed.",
                    target=target_ort,
                )
            )

        cuda_st = plan.get("cuda_status")
        lines.append("")
        lines.append(tr("ui.settings.autosetup.plan.sec3", "=== 3. NVIDIA CUDA / cuDNN LIBRARIES (./cuda/) ==="))
        if cuda_st is None:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.cuda_not_needed",
                    "  ℹ Additional CUDA DLLs are not needed for the selected profile.",
                )
            )
        elif plan.get("need_cuda_dl"):
            miss_req = cuda_st.get("missing_required") or []
            miss_opt = cuda_st.get("missing_optional") or []
            miss_all = miss_req + [x for x in miss_opt if x not in miss_req]
            items_s = ", ".join(miss_all) if miss_all else tr("ui.settings.autosetup.plan.missing_components", "missing components")
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.cuda_dl",
                    "  ⬇ Will verify and download to ./cuda/ (CUDA {maj}.x): {items}",
                    maj=cuda_st.get("cuda_major", "13"),
                    items=items_s,
                )
            )
        else:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.cuda_ok",
                    "  ✔ All CUDA {maj}.x + cuDNN 9 libraries are ready.",
                    maj=cuda_st.get("cuda_major", "13"),
                )
            )

        lines.append("")
        lines.append(tr("ui.settings.autosetup.plan.sec4", "=== 4. INDEPENDENT MODULE MODELS & RESOURCES ==="))
        mod_checks = plan.get("module_checks") or []
        if not mod_checks:
            lines.append(tr("ui.settings.autosetup.plan.no_modules", "  — No modules found."))
        else:
            for mc in mod_checks:
                ico = mc.get("icon") or "🧩"
                mname = mc.get("name") or mc.get("id") or "module"
                miss_m = mc.get("missing") or []
                if miss_m:
                    lines.append(
                        tr(
                            "ui.settings.autosetup.plan.mod_dl",
                            "  ⬇ {icon} {name}: will be downloaded ({items}) — {msg}",
                            icon=ico,
                            name=mname,
                            items=", ".join(miss_m),
                            msg=mc.get("message", ""),
                        )
                    )
                elif not mc.get("ok", True):
                    lines.append(
                        f"  ⚠ {ico} {mname}: {mc.get('message') or tr('mod.common.check_needed', 'needs check')}"
                    )
                else:
                    lines.append(
                        f"  ✔ {ico} {mname}: {mc.get('message') or tr('mod.common.ready', 'Ready')}"
                    )

        lines.append("")
        lines.append(tr("ui.settings.autosetup.plan.sec5", "=== 5. OPTIMAL SETTINGS (config['hardware']) ==="))
        cur_hw = (current_cfg or {}).get("hardware") or {}
        pred_hw = plan.get("predicted_hw") or {}
        hw_labels = {
            "ai_backend": tr("hw.setup.hw_label.ai_backend", "AI Backend"),
            "ai_threads": tr("hw.setup.hw_label.ai_threads", "ONNX/AI Threads"),
            "ai_max_fps_per_cam": tr("hw.setup.hw_label.ai_fps", "Max AI FPS/camera"),
            "video_decode_mode": tr("hw.setup.hw_label.decode", "Stream Decoding"),
            "display_grid_fps": tr("hw.setup.hw_label.grid_fps", "Camera Grid FPS"),
            "display_detail_fps": tr("hw.setup.hw_label.detail_fps", "Detail View FPS"),
            "display_resize_method": tr("hw.setup.hw_label.resize", "UI Resize Method"),
            "use_opencv_opencl": tr("hw.setup.hw_label.opencl", "OpenCV OpenCL (GPU UMat)"),
        }
        upd_tag = tr("ui.settings.autosetup.plan.will_update", "will be updated")
        opt_tag = tr("ui.settings.autosetup.plan.already_opt", "already optimal")
        for k, title in hw_labels.items():
            ov = cur_hw.get(k)
            nv = pred_hw.get(k)
            if ov != nv:
                lines.append(f"  • {title}: {ov} → {nv}  ({upd_tag})")
            else:
                lines.append(f"  • {title}: {nv}  ({opt_tag})")

        cam_recs = plan.get("camera_recommendations") or []
        lines.append("")
        lines.append(tr("ui.settings.autosetup.plan.sec6", "=== 6. RECORDING CODECS & CAMERA / TEMPLATE SETTINGS ==="))
        if cam_recs:
            for cr in cam_recs:
                lines.append(f"  • {cr}")
        else:
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.cams_ok",
                    "  ✔ Camera and template module settings are already optimal.",
                )
            )

        if plan.get("frozen"):
            lines.append("")
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.frozen_note",
                    "ℹ Running as compiled EXE — pip package installation (if needed) should be done via 1_SETUP.bat.",
                )
            )

        if str((current_cfg or {}).get("general", {}).get("operation_mode", "server")).strip().lower() == "operator":
            lines.append("")
            lines.append(
                tr(
                    "ui.settings.autosetup.plan.operator_note",
                    "ℹ OPERATOR MODE: AI and decoding parameters will be optimized, while operation mode remains 'Operator Mode' (no disk writes).",
                )
            )

        lines.append("")
        lines.append(
            tr(
                "ui.settings.autosetup.plan.footer",
                "Click '🚀 Confirm & Execute' to automatically download missing components, save config.json, and apply settings.",
            )
        )
        return "\n".join(lines)

    def _open_full_autosetup_dialog(self, autosetup_runner=None, plan_builder=None):
        if self._is_closing:
            return None
        if self._autosetup_dlg is not None:
            try:
                if self._autosetup_dlg.winfo_exists():
                    self._autosetup_dlg.deiconify()
                    self._autosetup_dlg.lift()
                    self._autosetup_dlg.focus_force()
                    return self._autosetup_dlg
            except Exception:
                pass
            self._autosetup_dlg = None

        if self._ort_installing or self._cuda_downloading:
            messagebox.showinfo(
                tr("ui.settings.autosetup.msg_title", "Full Auto-Setup"),
                tr(
                    "ui.settings.autosetup.busy_msg",
                    "Please wait for the current ONNX Runtime installation or CUDA DLL download to finish.",
                ),
                parent=self.win,
            )
            return None

        self._commit_current_page()
        draft_snapshot = copy.deepcopy(self.draft)

        dlg = tk.Toplevel(self.win)
        dlg.title(tr("ui.settings.autosetup.dlg.title", "Full System Auto-Setup (1-Click)"))
        dlg.configure(bg="#181a24")
        dlg.minsize(620, 460)
        dlg.transient(self.win)
        try:
            dlg.grab_set()
        except Exception:
            pass
        self._autosetup_dlg = dlg

        state = {
            "dlg": dlg,
            "phase": "scanning",
            "cancelled": False,
            "plan_ready": False,
            "done": False,
            "plan": None,
            "result": None,
            "error": None,
            "confirm_btn": None,
            "cancel_btn": None,
            "done_btn": None,
            "restart_btn": None,
        }
        self._autosetup_dlg_state = state

        def _close_dlg():
            if self._autosetup_running:
                return
            state["cancelled"] = True
            if self._autosetup_dlg is dlg:
                self._autosetup_dlg = None
            try:
                dlg.grab_release()
            except Exception:
                pass
            try:
                dlg.destroy()
            except Exception:
                pass

        dlg.protocol("WM_DELETE_WINDOW", _close_dlg)

        hdr = tk.Frame(dlg, bg="#1e2233", padx=16, pady=12, highlightthickness=1, highlightbackground="#2b2e3d")
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr,
            text=tr("ui.settings.autosetup.dlg.hdr_title", "🚀 1-Click Full Auto-Setup & Optimization Wizard"),
            fg="#00e5ff",
            bg="#1e2233",
            font=("Segoe UI", 12, "bold"),
            anchor=tk.W,
        ).pack(fill=tk.X)
        tk.Label(
            hdr,
            text=tr(
                "ui.settings.autosetup.dlg.hdr_sub",
                "Checks hardware, auto-downloads libraries/CUDA/models, and applies optimal parameters immediately.",
            ),
            fg="#9ba3b8",
            bg="#1e2233",
            font=("Segoe UI", 9),
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(2, 0))

        status_lbl = tk.Label(
            dlg,
            text=tr(
                "ui.settings.autosetup.dlg.scanning",
                "⏳ Scanning PC, Python packages, CUDA, and module resources...",
            ),
            fg="#ffcc00",
            bg="#181a24",
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
            padx=16,
            pady=8,
            wraplength=580,
            justify=tk.LEFT,
        )
        status_lbl.pack(side=tk.TOP, fill=tk.X)
        self._bind_auto_wrap(status_lbl, initial=580, min_wrap=300, pad=36)

        # Нижня панель кнопок (пакується до body з expand=True, щоб ніколи не витіснялась)
        btn_bar = tk.Frame(dlg, bg="#1b1d27", padx=16, pady=10, highlightthickness=1, highlightbackground="#2b2e3d")
        btn_bar.pack(side=tk.BOTTOM, fill=tk.X)

        cancel_btn = tk.Button(
            btn_bar,
            text=tr("ui.common.cancel", "Cancel"),
            command=_close_dlg,
            bg="#353849",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        )
        cancel_btn.pack(side=tk.RIGHT, padx=(6, 0))
        state["cancel_btn"] = cancel_btn

        body = tk.Frame(dlg, bg="#181a24", padx=16, pady=4)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Фаза 1: текст плану підтвердження
        plan_wrap = tk.Frame(body, bg="#181a24")
        plan_wrap.pack(fill=tk.BOTH, expand=True)
        plan_sb = tk.Scrollbar(plan_wrap, orient=tk.VERTICAL)
        plan_sb.pack(side=tk.RIGHT, fill=tk.Y)
        plan_text = tk.Text(
            plan_wrap,
            bg="#12141c",
            fg="#e6eaf5",
            insertbackground="#ffffff",
            font=("Consolas", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=10,
            pady=10,
            yscrollcommand=plan_sb.set,
        )
        plan_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        plan_sb.configure(command=plan_text.yview)
        plan_text.insert(
            tk.END,
            tr("ui.settings.autosetup.dlg.plan_loading", "System diagnostics in progress...\nPlease wait a few seconds."),
        )
        plan_text.configure(state=tk.DISABLED)

        # Фаза 2-3: прогрес-бар, живий лог та фінальний банер
        progress_wrap = tk.Frame(body, bg="#181a24")
        progress_lbl = tk.Label(
            progress_wrap,
            text=tr("ui.settings.autosetup.dlg.prep_lbl", "Preparing auto-setup..."),
            fg="#9ee8ff",
            bg="#181a24",
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
        )
        progress_lbl.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        progress_pb = ttk.Progressbar(progress_wrap, maximum=100, style="SettingsDark.Horizontal.TProgressbar")
        progress_pb.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        done_banner = tk.Frame(progress_wrap, bg="#172a23", padx=12, pady=8, highlightthickness=1, highlightbackground="#75e08b")
        done_banner_lbl = tk.Label(
            done_banner,
            text="",
            fg="#75e08b",
            bg="#172a23",
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=560,
        )
        done_banner_lbl.pack(fill=tk.X)
        self._bind_auto_wrap(done_banner_lbl, initial=560, min_wrap=300, pad=28)

        log_frame = tk.Frame(progress_wrap, bg="#181a24")
        log_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        log_sb = tk.Scrollbar(log_frame, orient=tk.VERTICAL)
        log_sb.pack(side=tk.RIGHT, fill=tk.Y)
        log_text = tk.Text(
            log_frame,
            bg="#12141c",
            fg="#d5dae8",
            font=("Consolas", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            padx=10,
            pady=10,
            yscrollcommand=log_sb.set,
            state=tk.DISABLED,
        )
        log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_sb.configure(command=log_text.yview)

        def _restart_now():
            self._autosetup_running = False
            if self._autosetup_dlg is dlg:
                self._autosetup_dlg = None
            try:
                dlg.grab_release()
            except Exception:
                pass
            try:
                dlg.destroy()
            except Exception:
                pass
            if self.on_restart_app_cb is not None:
                self.on_restart_app_cb()

        def _append_log(line: str):
            try:
                if not log_text.winfo_exists():
                    return
                log_text.configure(state=tk.NORMAL)
                log_text.insert(tk.END, str(line).rstrip() + "\n")
                log_text.see(tk.END)
                log_text.configure(state=tk.DISABLED)
            except Exception:
                pass

        def _start_execution():
            if self._autosetup_running or state.get("cancelled") or not state.get("plan_ready"):
                return
            self._autosetup_running = True
            state["phase"] = "running"
            dlg.protocol("WM_DELETE_WINDOW", lambda: None)

            try:
                plan_wrap.pack_forget()
                progress_wrap.pack(fill=tk.BOTH, expand=True)
                status_lbl.configure(
                    text=tr(
                        "ui.settings.autosetup.dlg.running_status",
                        "⏳ Running full auto-setup... Do not close this window until finished.",
                    ),
                    fg="#ffcc00",
                )
                confirm_btn.configure(state=tk.DISABLED, text=tr("ui.settings.autosetup.dlg.running_btn", "⏳ Running..."))
                cancel_btn.configure(state=tk.DISABLED)
            except Exception:
                pass

            def _on_prog(info: dict):
                def _ui_step():
                    if self._is_closing or state.get("cancelled"):
                        return
                    try:
                        if not dlg.winfo_exists():
                            return
                        pct = max(0, min(100, int((info or {}).get("pct", 0))))
                        progress_pb["value"] = pct
                        msg = str((info or {}).get("message") or "")
                        if msg:
                            progress_lbl.configure(text=msg)
                        line = str((info or {}).get("line") or msg)
                        if line:
                            _append_log(line)
                    except Exception:
                        pass

                self._ui_queue.put((_ui_step, ()))

            def _exec_worker():
                res_obj = None
                err_obj = None
                try:
                    fn_run = autosetup_runner or run_full_autosetup
                    res_obj = fn_run(
                        self.cfg_mgr.base_dir,
                        self.hw_monitor,
                        draft_snapshot,
                        registry=self.registry,
                        progress_cb=_on_prog,
                    )
                except Exception as exc:
                    err_obj = exc

                def _ui_done():
                    self._autosetup_running = False
                    if self._is_closing:
                        return
                    dlg.protocol("WM_DELETE_WINDOW", _close_dlg)
                    state["phase"] = "done"
                    state["done"] = True
                    state["result"] = res_obj
                    state["error"] = str(err_obj) if err_obj is not None else None

                    if err_obj is not None or not isinstance(res_obj, dict):
                        try:
                            progress_pb["value"] = 0
                            status_lbl.configure(
                                text=tr("ui.settings.autosetup.dlg.err_status", "✖ Auto-setup error: {err}", err=err_obj),
                                fg="#ff5555",
                            )
                            progress_lbl.configure(
                                text=tr("ui.settings.autosetup.dlg.err_aborted", "Auto-setup aborted due to an error."),
                                fg="#ff5555",
                            )
                            _append_log(tr("ui.settings.autosetup.dlg.err_log", "✖ Error: {err}", err=err_obj))
                            confirm_btn.pack_forget()
                            cancel_btn.configure(text=tr("ui.common.close", "Close"), state=tk.NORMAL)
                            state["done_btn"] = cancel_btn
                        except Exception:
                            pass
                        return

                    # Збереження та гаряче застосування конфігурації й модулів
                    new_cfg = res_obj.get("config")
                    if isinstance(new_cfg, dict):
                        self.cfg_mgr.save_data(new_cfg)
                        self.draft = self.cfg_mgr.get_snapshot()
                    if res_obj.get("caps") is not None:
                        self._last_caps = res_obj.get("caps")
                    if res_obj.get("cuda_status") is not None:
                        self._last_cuda_status = res_obj.get("cuda_status")

                    if self.camera_manager is not None:
                        try:
                            self.camera_manager.reload_from_registry(force_all=True)
                        except Exception as re_err:
                            print(f"[AutoSetup reload_from_registry]: {re_err}")

                    if self.on_apply_cb:
                        try:
                            self.on_apply_cb()
                        except Exception as app_err:
                            print(f"[AutoSetup on_apply_cb]: {app_err}")

                    hw_saved = (self.draft or {}).get("hardware") or {}
                    chosen_ai = str(hw_saved.get("ai_backend", "cpu")).strip().lower()
                    restart_req = bool(res_obj.get("restart_required"))
                    ok_all = bool(res_obj.get("ok", True))

                    summary_lines = []
                    upd_saved_tag = tr("ui.settings.autosetup.dlg.updated_saved", "updated and saved")
                    already_opt_tag = tr("ui.settings.autosetup.plan.already_opt", "already optimal")
                    for ch in (res_obj.get("hw_changes") or []):
                        if ch.get("changed"):
                            summary_lines.append(f"  • {ch['label']}: {ch['old']} → {ch['new']}  ({upd_saved_tag})")
                        else:
                            summary_lines.append(f"  • {ch['label']}: {ch['new']}  ({already_opt_tag})")
                    changed_mods = [m for m in (res_obj.get("module_changes") or []) if m.get("changed")]
                    if changed_mods:
                        summary_lines.append(
                            tr(
                                "ui.settings.autosetup.dlg.sum_mods",
                                "  • Camera module/codec parameters: updated {n} item(s).",
                                n=len(changed_mods),
                            )
                        )
                    if res_obj.get("installed_packages"):
                        summary_lines.append(
                            tr(
                                "ui.settings.autosetup.dlg.sum_pip",
                                "  • Python packages installed: {pkgs}",
                                pkgs=", ".join(res_obj["installed_packages"]),
                            )
                        )
                    if res_obj.get("ort_switched"):
                        summary_lines.append(
                            tr(
                                "ui.settings.autosetup.dlg.sum_ort",
                                "  • ONNX Runtime installed: {pkg}",
                                pkg=res_obj.get("ort_package"),
                            )
                        )
                    if res_obj.get("cuda_downloaded"):
                        summary_lines.append(
                            tr(
                                "ui.settings.autosetup.dlg.sum_cuda",
                                "  • CUDA/cuDNN libraries downloaded to ./cuda/.",
                            )
                        )

                    extra_parts = []
                    for w in (res_obj.get("warnings") or []):
                        extra_parts.append(f"⚠ {w}")
                    for e in (res_obj.get("errors") or []):
                        extra_parts.append(f"✖ {e}")
                    if restart_req:
                        extra_parts.append(
                            tr(
                                "ui.settings.autosetup.dlg.restart_note",
                                "⚠ Previous native library was already loaded in process memory. Configuration has been saved — restart the app to activate GPU changes.",
                            )
                        )

                    if restart_req:
                        hl = tr(
                            "ui.settings.autosetup.dlg.hl_restart",
                            "🚀 Auto-setup saved ({mode}) — application restart required:",
                            mode=chosen_ai.upper(),
                        )
                    elif not ok_all:
                        hl = tr(
                            "ui.settings.autosetup.dlg.hl_warn",
                            "⚠ Auto-setup completed with warnings ({mode}):",
                            mode=chosen_ai.upper(),
                        )
                    else:
                        hl = tr(
                            "ui.settings.autosetup.dlg.hl_ok",
                            "✔ Full auto-setup ({mode}) saved and applied!",
                            mode=chosen_ai.upper(),
                        )

                    self._hw_auto_note = {
                        "headline": hl,
                        "lines": summary_lines,
                        "extra_note": "\n".join(extra_parts),
                        "pending_save": False,
                        "restart_required": restart_req,
                        "is_gpu_ready": bool(chosen_ai != "cpu" and not restart_req),
                        "chosen_ai": chosen_ai,
                        "new_vals": {
                            "ai_backend": chosen_ai,
                            "ai_threads": _clamp_int(hw_saved.get("ai_threads", 2), 2, 1, 8),
                            "video_decode_mode": str(hw_saved.get("video_decode_mode", "cpu")).strip().lower(),
                            "use_opencv_opencl": bool(hw_saved.get("use_opencv_opencl", False)),
                        },
                        "cfg_badge": "",
                    }

                    if restart_req:
                        foot_txt = tr(
                            "ui.settings.autosetup.dlg.foot_restart",
                            "⚠ Auto-setup saved — restart the application to activate GPU libraries.",
                        )
                        foot_col = "#ffcc00"
                    elif not ok_all:
                        foot_txt = tr(
                            "ui.settings.autosetup.dlg.foot_warn",
                            "⚠ Auto-setup completed with warnings — see details.",
                        )
                        foot_col = "#ffcc00"
                    else:
                        foot_txt = tr(
                            "ui.settings.autosetup.dlg.foot_ok",
                            "✔ Full auto-setup saved and applied!",
                        )
                        foot_col = "#75e08b"
                    self._set_footer_status(foot_txt, fg=foot_col)

                    # Перебудовуємо сторінку налаштувань зі збереженням скролу
                    self._inspected_ai_mode = chosen_ai
                    self._rebuild_nav_tree(select_id=self._current_node_id, preserve_scroll=True)

                    # Оновлюємо інтерфейс діалогу у фінальний стан (Фаза 3)
                    try:
                        if not dlg.winfo_exists():
                            return
                        progress_pb["value"] = 100
                        if restart_req:
                            status_lbl.configure(
                                text=tr(
                                    "ui.settings.autosetup.dlg.done_status_restart",
                                    "⚠ Configuration saved and applied. Restart the app to activate updated libraries in RAM.",
                                ),
                                fg="#ffcc00",
                            )
                            done_banner.configure(bg="#332814", highlightbackground="#ffcc00")
                            done_banner_lbl.configure(
                                text=hl + ("\n" + "\n".join(extra_parts) if extra_parts else ""),
                                bg="#332814",
                                fg="#ffe082",
                            )
                        elif not ok_all:
                            status_lbl.configure(
                                text=tr(
                                    "ui.settings.autosetup.dlg.done_status_warn",
                                    "⚠ Auto-setup completed with warnings (configuration saved and applied).",
                                ),
                                fg="#ffcc00",
                            )
                            done_banner.configure(bg="#332814", highlightbackground="#ffcc00")
                            done_banner_lbl.configure(
                                text=hl + ("\n" + "\n".join(extra_parts) if extra_parts else ""),
                                bg="#332814",
                                fg="#ffe082",
                            )
                        else:
                            status_lbl.configure(
                                text=tr(
                                    "ui.settings.autosetup.dlg.done_status_ok",
                                    "✔ Full auto-setup completed successfully! Profile: {mode}.",
                                    mode=chosen_ai.upper(),
                                ),
                                fg="#75e08b",
                            )
                            ocl_state = (
                                tr("ui.common.on_short", "On")
                                if hw_saved.get("use_opencv_opencl")
                                else tr("ui.common.off_short", "Off")
                            )
                            done_banner.configure(bg="#172a23", highlightbackground="#75e08b")
                            done_banner_lbl.configure(
                                text=hl
                                + "\n"
                                + tr(
                                    "ui.settings.autosetup.dlg.done_summary_line",
                                    "AI: {mode}, threads={threads}, decode={dec}, OpenCL={ocl}.",
                                    mode=chosen_ai.upper(),
                                    threads=hw_saved.get("ai_threads"),
                                    dec=hw_saved.get("video_decode_mode"),
                                    ocl=ocl_state,
                                ),
                                bg="#172a23",
                                fg="#75e08b",
                            )
                        done_banner.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0), before=log_frame)

                        confirm_btn.pack_forget()
                        cancel_btn.configure(
                            text=tr("ui.settings.autosetup.dlg.done_btn", "Done (Close)"),
                            bg="#28a745",
                            fg="#ffffff",
                            state=tk.NORMAL,
                        )
                        state["done_btn"] = cancel_btn

                        if restart_req and self.on_restart_app_cb is not None and state["restart_btn"] is None:
                            r_btn = tk.Button(
                                btn_bar,
                                text=tr("ui.settings.autosetup.dlg.restart_now", "♻ Restart Application Now"),
                                command=_restart_now,
                                bg="#d97706",
                                fg="#ffffff",
                                relief=tk.FLAT,
                                font=("Segoe UI", 9, "bold"),
                                padx=14,
                                pady=6,
                                cursor="hand2",
                            )
                            r_btn.pack(side=tk.RIGHT, padx=(6, 0))
                            state["restart_btn"] = r_btn
                    except Exception:
                        pass

                self._ui_queue.put((_ui_done, ()))

            threading.Thread(target=_exec_worker, daemon=True).start()

        confirm_btn = tk.Button(
            btn_bar,
            text=tr("ui.settings.autosetup.dlg.confirm_btn", "🚀 Confirm & Execute"),
            command=_start_execution,
            state=tk.DISABLED,
            bg="#1565c0",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        )
        confirm_btn.pack(side=tk.RIGHT)
        state["confirm_btn"] = confirm_btn

        try:
            self.win.update_idletasks()
            w_par = max(400, int(self.win.winfo_width() or 860))
            h_par = max(400, int(self.win.winfo_height() or 560))
            px = int(self.win.winfo_rootx()) + max(0, (w_par - 720) // 2)
            py = int(self.win.winfo_rooty()) + max(0, (h_par - 560) // 2)
            dlg.geometry(format_geometry_str(px, py, 720, 560))
        except Exception:
            dlg.geometry("720x560")

        # Фонове сканування для побудови плану підтвердження
        def _scan_worker():
            plan_obj = None
            scan_err = None
            try:
                fn_plan = plan_builder or build_full_autosetup_plan
                plan_obj = fn_plan(
                    self.cfg_mgr.base_dir,
                    self.hw_monitor,
                    draft_snapshot,
                    registry=self.registry,
                )
            except Exception as exc:
                scan_err = exc

            def _apply_plan():
                if self._is_closing or state.get("cancelled"):
                    return
                try:
                    if not dlg.winfo_exists():
                        return
                except Exception:
                    return
                if scan_err is not None or not isinstance(plan_obj, dict):
                    state["error"] = str(scan_err)
                    status_lbl.configure(
                        text=tr("ui.settings.autosetup.dlg.scan_err_status", "✖ Failed to prepare auto-setup plan: {err}", err=scan_err),
                        fg="#ff5555",
                    )
                    plan_text.configure(state=tk.NORMAL)
                    plan_text.delete("1.0", tk.END)
                    plan_text.insert(
                        tk.END,
                        tr("ui.settings.autosetup.dlg.scan_err_body", "Diagnostic error:\n{err}", err=scan_err),
                    )
                    plan_text.configure(state=tk.DISABLED)
                    return

                state["plan"] = plan_obj
                state["plan_ready"] = True
                state["phase"] = "confirm"
                formatted = self._format_autosetup_plan_text(plan_obj, draft_snapshot)
                status_lbl.configure(
                    text=tr(
                        "ui.settings.autosetup.dlg.plan_ready",
                        "✔ Diagnostics complete. Review the plan below and confirm running auto-setup:",
                    ),
                    fg="#75e08b",
                )
                plan_text.configure(state=tk.NORMAL)
                plan_text.delete("1.0", tk.END)
                plan_text.insert(tk.END, formatted)
                plan_text.configure(state=tk.DISABLED)
                confirm_btn.configure(state=tk.NORMAL)

            self._ui_queue.put((_apply_plan, ()))

        threading.Thread(target=_scan_worker, daemon=True).start()
        return dlg

