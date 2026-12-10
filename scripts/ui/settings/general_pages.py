import os
import re
import copy
import tkinter as tk
from tkinter import ttk, messagebox, colorchooser

from scripts.core.i18n import (
    DEFAULT_LANGUAGE,
    get_language,
    get_language_label,
    list_languages,
    normalize_language_code,
    parse_language_code,
    tr,
)
from scripts.ui.helpers import (
    format_geometry_str,
    style_dark_combobox_popdown,
)
from scripts.ui.settings.common import (
    _get_grid_mode_choices,
    _clamp_int,
    _clamp_float,
    _contrast_fg_for_hex,
)


class GeneralPagesMixin:
    def _build_page_general(self, parent):
        self._section_header(
            parent,
            tr("ui.settings.general.title", "⚙ General Settings"),
            tr(
                "ui.settings.general.subtitle",
                "Interface language, access password & link encryption, operation mode, root archive folder, Windows autostart, kiosk mode, and window layout.",
            ),
        )
        gen = self.draft.setdefault("general", {})
        card = self._make_card(parent, tr("ui.settings.general.card_main", "Basic settings"))

        lang_items = list_languages()
        lang_labels = [m["label"] for m in lang_items]
        cur_lang_code = normalize_language_code(gen.get("language") or get_language()) or DEFAULT_LANGUAGE
        lang_var = tk.StringVar(value=get_language_label(cur_lang_code))
        self._lang_var = lang_var

        has_pwd = bool(self.cfg_mgr.has_password())
        cur_mode = str(gen.get("operation_mode", "server")).strip().lower()
        if cur_mode not in ("server", "operator") or not has_pwd:
            cur_mode = "server"
        op_mode_var = tk.StringVar(value=cur_mode)
        arch_var = tk.StringVar(value=str(gen.get("archive_root", "")))
        min_disk_var = tk.StringVar(value=str(gen.get("min_free_disk_gb", 2.0)))
        auto_var = tk.BooleanVar(value=bool(gen.get("autostart_os_and_play", False)))
        kiosk_var = tk.BooleanVar(value=bool(gen.get("kiosk_mode", False)))

        arch_controls = []
        op_note_holder = [None]
        op_row_holder = [None]
        rb_op_holder = [None]

        def _sync_mode_ui(*_):
            pwd_ok = bool(self.cfg_mgr.has_password())
            if not pwd_ok and str(op_mode_var.get() or "server").strip().lower() == "operator":
                op_mode_var.set("server")
                gen["operation_mode"] = "server"
            rb_op_w = rb_op_holder[0]
            if rb_op_w is not None:
                try:
                    rb_op_w.configure(state=tk.NORMAL if pwd_ok else tk.DISABLED)
                except Exception:
                    pass
            is_op = pwd_ok and (str(op_mode_var.get() or "server").strip().lower() == "operator")
            for w in arch_controls:
                try:
                    w.configure(state=tk.DISABLED if is_op else tk.NORMAL)
                except Exception:
                    pass
            nlbl = op_note_holder[0]
            if nlbl is not None:
                try:
                    if is_op:
                        if str(nlbl.winfo_manager()) != "pack":
                            if op_row_holder[0] is not None:
                                nlbl.pack(fill=tk.X, pady=(4, 6), after=op_row_holder[0])
                            else:
                                nlbl.pack(fill=tk.X, pady=(4, 6))
                    else:
                        nlbl.pack_forget()
                except Exception:
                    pass

        def _commit():
            chosen_lang = parse_language_code(lang_var.get(), fallback=cur_lang_code or DEFAULT_LANGUAGE)
            gen["language"] = chosen_lang
            m_val = str(op_mode_var.get() or "server").strip().lower()
            gen["operation_mode"] = "operator" if (m_val == "operator" and self.cfg_mgr.has_password()) else "server"
            gen["archive_root"] = arch_var.get().strip() or self.cfg_mgr.get_archive_root()
            gen["min_free_disk_gb"] = _clamp_float(min_disk_var.get(), 2.0, 0.0, 500.0)
            gen["autostart_os_and_play"] = bool(auto_var.get())
            gen["kiosk_mode"] = bool(kiosk_var.get())

        def _on_mode_change():
            _commit()
            _sync_mode_ui()
            if gen["operation_mode"] == "operator":
                self._set_footer_status(
                    tr("ui.settings.general.mode_op_hint", "Operator mode selected: disk writing will be disabled (click 'Apply')."),
                    fg="#ffcc00",
                )
            else:
                self._set_footer_status(
                    tr("ui.settings.general.mode_srv_hint", "Server mode selected: all features and disk recording enabled (click 'Apply')."),
                    fg="#75e08b",
                )

        self._page_committers.append(_commit)

        def _w_lang(box, bg):
            cb = ttk.Combobox(
                box,
                textvariable=lang_var,
                values=lang_labels,
                state="readonly",
                width=44,
                style="SettingsDark.TCombobox",
            )
            cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
            style_dark_combobox_popdown(cb)

            def _on_lang_selected(e=None):
                _commit()
                self._set_footer_status(
                    tr(
                        "ui.settings.general.lang_selected_hint",
                        "Selected language: {lang} (click 'Apply' to switch and save).",
                        lang=lang_var.get(),
                    ),
                    fg="#00e5ff",
                )

            cb.bind("<<ComboboxSelected>>", _on_lang_selected)
            self._lang_combo = cb
            return cb

        self._add_row(card, tr("ui.settings.general.lang_label", "Application language:"), "general.language", _w_lang)

        def _w_password(box, bg):
            pwd_wrap = tk.Frame(box, bg=bg)
            pwd_wrap.pack(fill=tk.X, expand=True)

            pwd_status_lbl = tk.Label(
                pwd_wrap,
                text="",
                fg="#9ee8ff",
                bg=bg,
                font=("Segoe UI", 9, "bold"),
                justify=tk.LEFT,
                wraplength=420,
                anchor=tk.W,
            )
            pwd_status_lbl.pack(fill=tk.X, anchor=tk.W)
            self._bind_auto_wrap(pwd_status_lbl, initial=420, min_wrap=200)

            pwd_btn_row = tk.Frame(pwd_wrap, bg=bg)
            pwd_btn_row.pack(fill=tk.X, pady=(6, 0))

            def _refresh_pwd_ui():
                if not pwd_wrap.winfo_exists():
                    return
                for ch in list(pwd_btn_row.winfo_children()):
                    try:
                        ch.destroy()
                    except Exception:
                        pass

                has_pwd = bool(self.cfg_mgr.has_password())
                if has_pwd:
                    pwd_status_lbl.configure(
                        text=tr(
                            "ui.settings.general.pwd_status_on",
                            "🔒 Password enabled — requested at startup, video links are encrypted",
                        ),
                        fg="#75e08b",
                    )
                    tk.Button(
                        pwd_btn_row,
                        text=tr("ui.settings.general.pwd_btn_change", "🔑 Change password..."),
                        command=lambda: self._open_password_dialog("change", on_done=_on_pwd_updated),
                        bg="#007acc",
                        fg="#ffffff",
                        activebackground="#0066ad",
                        activeforeground="#ffffff",
                        relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"),
                        padx=10,
                        pady=4,
                        cursor="hand2",
                    ).pack(side=tk.LEFT, padx=(0, 6))
                    tk.Button(
                        pwd_btn_row,
                        text=tr("ui.settings.general.pwd_btn_remove", "🔓 Remove password..."),
                        command=lambda: self._open_password_dialog("remove", on_done=_on_pwd_updated),
                        bg="#44252a",
                        fg="#ff8888",
                        activebackground="#5a3037",
                        activeforeground="#ffffff",
                        relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"),
                        padx=10,
                        pady=4,
                        cursor="hand2",
                    ).pack(side=tk.LEFT)
                else:
                    pwd_status_lbl.configure(
                        text=tr(
                            "ui.settings.general.pwd_status_off",
                            "🔓 Password not set — immediate login, video links are unencrypted",
                        ),
                        fg="#9ee8ff",
                    )
                    tk.Button(
                        pwd_btn_row,
                        text=tr("ui.settings.general.pwd_btn_set", "🔑 Set password..."),
                        command=lambda: self._open_password_dialog("set", on_done=_on_pwd_updated),
                        bg="#233b56",
                        fg="#00e5ff",
                        activebackground="#2c4a6b",
                        activeforeground="#ffffff",
                        relief=tk.FLAT,
                        font=("Segoe UI", 8, "bold"),
                        padx=10,
                        pady=4,
                        cursor="hand2",
                    ).pack(side=tk.LEFT)

            def _on_pwd_updated(mode_done: str):
                try:
                    snap_auth = (self.cfg_mgr.get_snapshot().get("general") or {}).get("auth") or {"enabled": False}
                    self.draft.setdefault("general", {})["auth"] = copy.deepcopy(snap_auth)
                except Exception:
                    pass
                if self.camera_manager is not None:
                    try:
                        self.camera_manager.refresh_camera_meta()
                    except Exception:
                        pass
                _refresh_pwd_ui()
                _sync_mode_ui()
                _commit()
                if mode_done == "set":
                    self._set_footer_status(
                        tr(
                            "ui.settings.general.pwd_footer_set",
                            "✔ Access password set and video source links encrypted!",
                        ),
                        fg="#75e08b",
                    )
                elif mode_done == "change":
                    self._set_footer_status(
                        tr(
                            "ui.settings.general.pwd_footer_changed",
                            "✔ Password changed and video source links re-encrypted!",
                        ),
                        fg="#75e08b",
                    )
                elif mode_done == "remove":
                    self._set_footer_status(
                        tr(
                            "ui.settings.general.pwd_footer_removed",
                            "✔ Password removed and video source links decrypted.",
                        ),
                        fg="#ffcc00",
                    )

            _refresh_pwd_ui()
            return pwd_wrap

        self._add_row(card, tr("ui.settings.general.pwd_label", "Access password:"), "general.password", _w_password)

        def _w_mode(box, bg):
            rb_srv = tk.Radiobutton(
                box,
                text=tr("ui.settings.general.mode_server_opt", "🖥 Server Mode — disk recording, archive, and full features"),
                variable=op_mode_var,
                value="server",
                command=_on_mode_change,
                bg=bg,
                fg="#75e08b",
                selectcolor="#252836",
                activebackground=bg,
                activeforeground="#75e08b",
                font=("Segoe UI", 9, "bold"),
                anchor=tk.W,
                cursor="hand2",
            )
            rb_srv.pack(anchor=tk.W)
            rb_op = tk.Radiobutton(
                box,
                text=tr("ui.settings.general.mode_operator_opt", "👤 Operator Mode — live monitoring and AI without disk writes (requires password)"),
                variable=op_mode_var,
                value="operator",
                command=_on_mode_change,
                bg=bg,
                fg="#ffcc00",
                disabledforeground="#6e7385",
                selectcolor="#252836",
                activebackground=bg,
                activeforeground="#ffcc00",
                font=("Segoe UI", 9, "bold"),
                anchor=tk.W,
                cursor="hand2",
                state=tk.NORMAL if self.cfg_mgr.has_password() else tk.DISABLED,
            )
            rb_op.pack(anchor=tk.W, pady=(2, 0))
            rb_op_holder[0] = rb_op
            return box

        op_row, _ = self._add_row(card, tr("ui.settings.general.mode_label", "Operation mode:"), "general.operation_mode", _w_mode)
        op_row_holder[0] = op_row

        op_note_lbl = tk.Label(
            card,
            text=tr(
                "ui.settings.general.mode_op_note",
                "⚠ In Operator Mode all disk writes are disabled: video recording, snapshot capture (plates, faces, people), faces.txt updates/editing, auto-cleanup, and window position auto-saving do not run. Existing saved server settings remain preserved when switching back to Server Mode.",
            ),
            fg="#ffcc00",
            bg="#2c2416",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=6,
            justify=tk.LEFT,
            wraplength=440,
            anchor=tk.W,
            highlightthickness=1,
            highlightbackground="#66521e",
        )
        self._bind_auto_wrap(op_note_lbl, initial=440, min_wrap=220, pad=24)
        op_note_holder[0] = op_note_lbl

        def _w_archive(box, bg):
            e = tk.Entry(box, textvariable=arch_var, bg="#252836", fg="#ffffff", disabledbackground="#1a1c26", disabledforeground="#7d8499", insertbackground="white", relief=tk.FLAT, font=("Segoe UI", 9))
            e.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))

            def _browse():
                if self._is_draft_operator_mode():
                    return
                chosen = self._ask_archive_folder(initialdir=arch_var.get() or self.cfg_mgr.base_dir)
                if chosen:
                    arch_var.set(chosen)
                    _commit()

            def _open_dir():
                p = arch_var.get().strip()
                if not p:
                    return
                if self._is_draft_operator_mode() or self.cfg_mgr.is_operator_mode():
                    if not os.path.isdir(p):
                        messagebox.showinfo(
                            tr("ui.common.operator_mode", "Operator Mode"),
                            tr(
                                "ui.settings.general.op_no_dir_msg",
                                "Archive folder does not exist yet ({path}).\nCreating folders on disk is disabled in Operator Mode.",
                                path=p,
                            ),
                            parent=self.win,
                        )
                        return
                else:
                    os.makedirs(p, exist_ok=True)
                try:
                    os.startfile(p)
                except Exception:
                    pass

            btn_browse = tk.Button(box, text=tr("ui.common.browse", "📁 Browse..."), command=_browse, bg="#2f3346", fg="#ffffff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2")
            btn_browse.pack(side=tk.LEFT, padx=(0, 4))
            btn_open = tk.Button(box, text=tr("ui.common.open", "Open"), command=_open_dir, bg="#2f3346", fg="#00e5ff", relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=4, cursor="hand2")
            btn_open.pack(side=tk.LEFT)
            arch_controls.extend([e, btn_browse])
            return e

        self._add_row(card, tr("ui.settings.general.archive_root_label", "Root archive folder:"), "general.archive_root", _w_archive)

        def _w_min_disk(box, bg):
            sp = tk.Spinbox(
                box, from_=0.0, to=500.0, increment=0.5, textvariable=min_disk_var, width=8,
                bg="#252836", fg="#ffffff",
                disabledbackground="#1a1c26", disabledforeground="#7d8499",
                buttonbackground="#2f3346", relief=tk.FLAT,
                font=("Segoe UI", 9), command=_commit,
            )
            sp.bind("<FocusOut>", lambda _e: _commit(), add="+")
            sp.bind("<Return>", lambda _e: _commit(), add="+")
            sp.pack(side=tk.LEFT)
            tk.Label(
                box,
                text=tr("ui.settings.general.min_disk_hint", "  GB (0 = disabled; oldest archive files are pruned when free space drops below limit)"),
                fg="#9ba3b8", bg=bg, font=("Segoe UI", 8),
            ).pack(side=tk.LEFT)
            arch_controls.append(sp)
            return sp

        self._add_row(
            card,
            tr("ui.settings.general.min_disk_label", "Min free disk space (GB):"),
            "general.min_free_disk_gb",
            _w_min_disk,
        )

        def _w_check(var, text):
            def _fn(box, bg):
                cb = tk.Checkbutton(
                    box, text=text, variable=var, command=_commit,
                    bg=bg, fg="#ffffff", selectcolor="#252836",
                    activebackground=bg, activeforeground="#ffffff", font=("Segoe UI", 9)
                )
                cb.pack(side=tk.LEFT)
                return cb
            return _fn

        self._add_row(
            card,
            tr("ui.settings.general.autostart_label", "Windows startup:"),
            "general.autostart_os_and_play",
            _w_check(auto_var, tr("ui.settings.general.autostart_chk", "Add to Windows startup and start cameras automatically")),
        )
        self._add_row(
            card,
            tr("ui.settings.general.kiosk_label", "Kiosk mode:"),
            "general.kiosk_mode",
            _w_check(kiosk_var, tr("ui.settings.general.kiosk_chk", "Block standard exit (exit via Ctrl+Alt+Shift+Q only)")),
        )
        _sync_mode_ui()

        win_card = self._make_card(parent, tr("ui.settings.general.win_card", "Window positions on monitors"))
        win_desc = tk.Label(
            win_card,
            text=tr(
                "ui.settings.general.win_desc",
                "All windows (camera grid, individual camera windows, ROI crop, and settings) are independent:\njust drag them onto any monitor — coordinates and maximized state save automatically.",
            ),
            fg="#9ba3b8", bg=str(win_card.cget("bg")), font=("Segoe UI", 9), justify=tk.LEFT, anchor=tk.W, wraplength=440
        )
        win_desc.pack(fill=tk.X, pady=(0, 8))
        self._bind_auto_wrap(win_desc, initial=440, min_wrap=220)

        def _reset_window_positions():
            self.draft["windows"] = {
                "grid": {"left": 40, "top": 30, "width": 1280, "height": 760, "maximized": False},
                "people": {"left": 120, "top": 70, "width": 1180, "height": 760, "maximized": False},
                "plates": {"left": 140, "top": 80, "width": 1180, "height": 760, "maximized": False},
                "settings": {"left": 100, "top": 60, "width": 1080, "height": 740, "maximized": False},
            }
            for idx, cam in enumerate(self.draft.get("cameras") or []):
                cam["window"] = {"left": 80 + idx * 30, "top": 60 + idx * 30, "width": 1160, "height": 720, "maximized": False}
                cam["roi_window"] = {"left": 60, "top": 50, "width": 520, "height": 360, "maximized": False}
            for idx, mon in enumerate(self.draft.get("camera_monitors") or []):
                if isinstance(mon, dict):
                    mon["window"] = {"left": 40 + idx * 30, "top": 30 + idx * 30, "width": 1280, "height": 760, "maximized": False}
            self._set_footer_status(
                tr("ui.settings.general.win_reset_msg", "Window positions reset in draft — click 'Apply'."),
                fg="#00e5ff",
            )

        tk.Button(
            win_card,
            text=tr("ui.settings.general.win_reset_btn", "📍 Reset saved positions of all windows to main monitor"),
            command=_reset_window_positions,
            bg="#2e3142", fg="#00e5ff", relief=tk.FLAT, font=("Segoe UI", 9, "bold"),
            padx=12, pady=6, cursor="hand2"
        ).pack(anchor=tk.W)

    # ------------------------------------------------------------------
    # Сторінка 2: Сітка камер
    # ------------------------------------------------------------------
    def _build_page_grid(self, parent, grid_dict: dict = None):
        if grid_dict is None:
            self._section_header(
                parent,
                tr("ui.settings.grid.title", "▦ Camera Grid Settings"),
                tr("ui.settings.grid.subtitle", "The main grid always uses the compressed sub-stream (sub_source) to save CPU/GPU."),
            )
            grid = self.draft.setdefault("grid", {})
        else:
            grid = grid_dict
        card = self._make_card(
            parent,
            tr("ui.settings.grid.card_layout", "Tile Layout & Appearance"),
            tr("ui.settings.grid.subtitle", "The main grid always uses the compressed sub-stream (sub_source) to save CPU/GPU.") if grid_dict is not None else "",
        )

        mode_choices = _get_grid_mode_choices()
        mode_var = tk.StringVar(value=self._choice_label_for(mode_choices, str(grid.get("mode", "auto"))))
        rows_var = tk.StringVar(value=str(grid.get("rows", 2)))
        cols_var = tk.StringVar(value=str(grid.get("cols", 2)))
        bw_var = tk.StringVar(value=str(grid.get("border_width", 2)))
        gap_var = tk.StringVar(value=str(grid.get("tile_gap", 4)))
        bcol_var = tk.StringVar(value=str(grid.get("border_color", "#00e5ff")))
        acol_var = tk.StringVar(value=str(grid.get("active_border_color", "#00ff88")))
        ocol_var = tk.StringVar(value=str(grid.get("offline_border_color", "#ff4444")))
        lbl_var = tk.BooleanVar(value=bool(grid.get("show_labels", True)))
        st_var = tk.BooleanVar(value=bool(grid.get("show_status", True)))
        fps_var = tk.BooleanVar(value=bool(grid.get("show_fps", True)))

        rows_spin_holder = []
        cols_spin_holder = []

        def _commit():
            m = self._choice_key_from(mode_choices, mode_var.get(), "auto")
            grid["mode"] = "manual" if m == "manual" else "auto"
            grid["rows"] = _clamp_int(rows_var.get(), 2, 1, 8)
            grid["cols"] = _clamp_int(cols_var.get(), 2, 1, 8)
            grid["border_width"] = _clamp_int(bw_var.get(), 2, 1, 10)
            grid["tile_gap"] = _clamp_int(gap_var.get(), 4, 0, 20)
            grid["border_color"] = bcol_var.get().strip() or "#00e5ff"
            grid["active_border_color"] = acol_var.get().strip() or "#00ff88"
            grid["offline_border_color"] = ocol_var.get().strip() or "#ff4444"
            grid["show_labels"] = bool(lbl_var.get())
            grid["show_status"] = bool(st_var.get())
            grid["show_fps"] = bool(fps_var.get())

        self._page_committers.append(_commit)

        def _sync_manual_state(*_):
            is_man = (self._choice_key_from(mode_choices, mode_var.get(), "auto") == "manual")
            st = tk.NORMAL if is_man else tk.DISABLED
            btn_bg = "#2f3346" if is_man else "#222533"
            for w in rows_spin_holder + cols_spin_holder:
                try:
                    w.configure(state=st, buttonbackground=btn_bg)
                except Exception:
                    pass
            _commit()

        def _w_mode(box, bg):
            cb = ttk.Combobox(
                box,
                textvariable=mode_var,
                values=[lbl for _, lbl in mode_choices],
                state="readonly",
                width=18,
                style="SettingsDark.TCombobox",
            )
            cb.pack(side=tk.LEFT)
            style_dark_combobox_popdown(cb)
            cb.bind("<<ComboboxSelected>>", _sync_manual_state)
            tk.Label(
                box,
                text=tr("ui.settings.grid.mode_hint", "  (auto = fit camera count, manual = rows × cols)"),
                fg="#9ba3b8", bg=bg, font=("Segoe UI", 8),
            ).pack(side=tk.LEFT)
            return cb

        self._add_row(card, tr("ui.settings.grid.mode_label", "Grid layout mode:"), "grid.mode", _w_mode)

        def _w_spin(var, from_, to_, holder):
            def _fn(box, bg):
                sp = tk.Spinbox(
                    box, from_=from_, to=to_, textvariable=var, width=8,
                    bg="#252836", fg="#ffffff",
                    disabledbackground="#1a1c26", disabledforeground="#7d8499",
                    buttonbackground="#2f3346", relief=tk.FLAT,
                    font=("Segoe UI", 9), command=_commit
                )
                sp.bind("<FocusOut>", lambda _e: _commit(), add="+")
                sp.bind("<Return>", lambda _e: _commit(), add="+")
                sp.pack(side=tk.LEFT)
                holder.append(sp)
                return sp
            return _fn

        self._add_row(card, tr("ui.settings.grid.rows_label", "Rows (manual):"), "grid.rows", _w_spin(rows_var, 1, 8, rows_spin_holder))
        self._add_row(card, tr("ui.settings.grid.cols_label", "Columns (manual):"), "grid.cols", _w_spin(cols_var, 1, 8, cols_spin_holder))
        _sync_manual_state()

        def _w_color(var):
            def _fn(box, bg):
                e = tk.Entry(box, textvariable=var, width=12, bg="#252836", fg="#ffffff", insertbackground="white", relief=tk.FLAT, font=("Consolas", 9))
                e.pack(side=tk.LEFT, ipady=3, padx=(0, 8))
                swatch = tk.Button(box, text=tr("ui.settings.grid.pick_color_btn", "  Pick color  "), relief=tk.FLAT, cursor="hand2", font=("Segoe UI", 8, "bold"))

                def _refresh_swatch(*_):
                    col = var.get().strip()
                    if re.match(r"^#[0-9a-fA-F]{6}$", col):
                        swatch.configure(bg=col, fg=_contrast_fg_for_hex(col))

                def _pick():
                    initial = var.get().strip() if re.match(r"^#[0-9a-fA-F]{6}$", var.get().strip()) else "#00e5ff"
                    _, hex_c = colorchooser.askcolor(color=initial, parent=self.win, title=tr("ui.settings.grid.pick_color_title", "Choose border color"))
                    if hex_c:
                        var.set(hex_c)
                        _commit()

                swatch.configure(command=_pick)
                swatch.pack(side=tk.LEFT)
                var.trace_add("write", _refresh_swatch)
                _refresh_swatch()
                return e
            return _fn

        self._add_row(card, tr("ui.settings.grid.border_color_label", "Grid line color:"), "grid.border_color", _w_color(bcol_var))
        self._add_row(card, tr("ui.settings.grid.active_border_label", "Active window color:"), "grid.active_border_color", _w_color(acol_var))
        self._add_row(card, tr("ui.settings.grid.offline_border_label", "Connection lost color:"), "grid.offline_border_color", _w_color(ocol_var))
        self._add_row(card, tr("ui.settings.grid.border_width_label", "Grid line thickness (px):"), "grid.border_width", _w_spin(bw_var, 1, 10, []))
        self._add_row(card, tr("ui.settings.grid.tile_gap_label", "Outer grid margin (px):"), "grid.tile_gap", _w_spin(gap_var, 0, 20, []))

        def _w_chk(var, text):
            def _fn(box, bg):
                cb = tk.Checkbutton(box, text=text, variable=var, command=_commit, bg=bg, fg="#ffffff", selectcolor="#252836", activebackground=bg, activeforeground="#ffffff", font=("Segoe UI", 9))
                cb.pack(side=tk.LEFT)
                return cb
            return _fn

        self._add_row(card, tr("ui.settings.grid.show_labels_label", "Camera label:"), "grid.show_labels", _w_chk(lbl_var, tr("ui.settings.grid.show_labels_chk", "Show camera name on tile")))
        self._add_row(card, tr("ui.settings.grid.show_status_label", "Status indicators:"), "grid.show_status", _w_chk(st_var, tr("ui.settings.grid.show_status_chk", "Show ● REC (codec) and active modules")))
        self._add_row(card, tr("ui.settings.grid.show_fps_label", "Frame rate:"), "grid.show_fps", _w_chk(fps_var, tr("ui.settings.grid.show_fps_chk", "Show current sub-stream FPS on tile")))


    def _open_password_dialog(self, mode: str, on_done=None):
        if mode not in ("set", "change", "remove"):
            return

        dlg = tk.Toplevel(self.win)
        try:
            dlg.withdraw()
        except Exception:
            pass
        dlg.configure(bg="#141620")
        dlg.resizable(False, False)
        dlg.transient(self.win)

        if mode == "set":
            dlg.title(tr("ui.settings.general.pwd_dlg_title_set", "🔑 Set Access Password"))
            desc_txt = tr(
                "ui.settings.general.pwd_desc_set",
                "When set, the password is requested on launch and all camera video source links in config.json are encrypted.",
            )
            submit_txt = tr("ui.settings.general.pwd_btn_save_set", "🔒 Set Password")
            submit_bg = "#007acc"
        elif mode == "change":
            dlg.title(tr("ui.settings.general.pwd_dlg_title_change", "🔑 Change Access Password"))
            desc_txt = tr(
                "ui.settings.general.pwd_desc_change",
                "Enter the current password and a new password. All saved video source links will be re-encrypted immediately.",
            )
            submit_txt = tr("ui.settings.general.pwd_btn_save_change", "🔑 Change Password")
            submit_bg = "#007acc"
        else:
            dlg.title(tr("ui.settings.general.pwd_dlg_title_remove", "🔓 Remove Access Password"))
            desc_txt = tr(
                "ui.settings.general.pwd_desc_remove",
                "Enter the current password to remove login protection and store video source links unencrypted in config.json.",
            )
            submit_txt = tr("ui.settings.general.pwd_btn_save_remove", "🔓 Remove Password")
            submit_bg = "#7a2c32"

        card = tk.Frame(
            dlg,
            bg="#1c1f2b",
            padx=20,
            pady=16,
            highlightthickness=1,
            highlightbackground="#2b3042",
        )
        card.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        tk.Label(
            card,
            text=desc_txt,
            fg="#c8d0e4",
            bg="#1c1f2b",
            font=("Segoe UI", 9),
            justify=tk.LEFT,
            wraplength=390,
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(0, 12))

        entries = []
        cur_var = tk.StringVar(value="")
        new_var = tk.StringVar(value="")
        conf_var = tk.StringVar(value="")
        cur_entry = None
        new_entry = None

        def _add_pwd_field(label_txt: str, var: tk.StringVar):
            tk.Label(
                card,
                text=label_txt,
                fg="#d8deef",
                bg="#1c1f2b",
                font=("Segoe UI", 9, "bold"),
                anchor=tk.W,
            ).pack(fill=tk.X, pady=(0, 3))
            ent = tk.Entry(
                card,
                textvariable=var,
                show="•",
                bg="#252836",
                fg="#ffffff",
                insertbackground="#ffffff",
                relief=tk.FLAT,
                font=("Segoe UI", 10),
                width=36,
            )
            ent.pack(fill=tk.X, ipady=5, pady=(0, 9))
            entries.append(ent)
            return ent

        if mode in ("change", "remove"):
            cur_entry = _add_pwd_field(tr("ui.auth.pwd_current_label", "Current password:"), cur_var)
        if mode in ("set", "change"):
            new_entry = _add_pwd_field(tr("ui.auth.pwd_new_label", "New password:"), new_var)
            _add_pwd_field(tr("ui.auth.pwd_confirm_label", "Confirm password:"), conf_var)

        show_var = tk.BooleanVar(value=False)

        def _toggle_show():
            ch = "" if show_var.get() else "•"
            for ent in entries:
                try:
                    ent.configure(show=ch)
                except Exception:
                    pass

        tk.Checkbutton(
            card,
            text=tr("ui.auth.show_pwd", "Show passwords"),
            variable=show_var,
            command=_toggle_show,
            bg="#1c1f2b",
            fg="#c8d0e4",
            selectcolor="#252836",
            activebackground="#1c1f2b",
            activeforeground="#ffffff",
            font=("Segoe UI", 8),
            anchor=tk.W,
            cursor="hand2",
        ).pack(anchor=tk.W, pady=(0, 6))

        err_var = tk.StringVar(value="")
        tk.Label(
            card,
            textvariable=err_var,
            fg="#ff6b6b",
            bg="#1c1f2b",
            font=("Segoe UI", 9, "bold"),
            justify=tk.LEFT,
            wraplength=390,
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(0, 8))

        btn_row = tk.Frame(card, bg="#1c1f2b")
        btn_row.pack(fill=tk.X)

        state = {"busy": False}

        def _close():
            if state["busy"]:
                return
            try:
                dlg.destroy()
            except Exception:
                pass

        def _submit(event=None):
            if state["busy"]:
                return "break"
            cur_pw = cur_var.get()
            new_pw = new_var.get()
            conf_pw = conf_var.get()

            if mode in ("change", "remove") and not cur_pw:
                err_var.set(tr("ui.auth.err_empty", "Please enter the password."))
                if cur_entry is not None:
                    cur_entry.focus_set()
                return "break"

            if mode in ("set", "change"):
                if not new_pw:
                    err_var.set(tr("ui.auth.err_empty", "Please enter the password."))
                    if new_entry is not None:
                        new_entry.focus_set()
                    return "break"
                if new_pw != conf_pw:
                    err_var.set(tr("ui.auth.err_mismatch", "Passwords do not match."))
                    if new_entry is not None:
                        new_entry.selection_range(0, tk.END)
                        new_entry.focus_set()
                    return "break"

            state["busy"] = True
            btn_ok.configure(state=tk.DISABLED)
            err_var.set("")
            try:
                dlg.update_idletasks()
            except Exception:
                pass

            try:
                if mode == "set":
                    self.cfg_mgr.set_password(new_pw)
                    ok = True
                elif mode == "change":
                    ok = self.cfg_mgr.change_password(cur_pw, new_pw)
                else:
                    ok = self.cfg_mgr.remove_password(cur_pw)
            except Exception as e:
                state["busy"] = False
                try:
                    btn_ok.configure(state=tk.NORMAL)
                    err_var.set(str(e))
                except Exception:
                    pass
                return "break"

            state["busy"] = False
            if not ok:
                try:
                    btn_ok.configure(state=tk.NORMAL)
                    wait_s = float(getattr(self.cfg_mgr, "get_rate_limit_wait", lambda: 0.0)())
                    if wait_s > 0.0:
                        err_var.set(
                            tr(
                                "ui.auth.err_rate_limited",
                                "Too many attempts. Wait {sec} s.",
                                sec=max(1, int(round(wait_s))),
                            )
                        )
                    else:
                        err_var.set(tr("ui.auth.err_wrong", "Incorrect password. Try again."))
                    if cur_entry is not None:
                        cur_entry.selection_range(0, tk.END)
                        cur_entry.focus_set()
                except Exception:
                    pass
                return "break"

            try:
                dlg.destroy()
            except Exception:
                pass
            if callable(on_done):
                on_done(mode)
            return "break"

        tk.Button(
            btn_row,
            text=tr("ui.common.cancel", "Cancel"),
            command=_close,
            bg="#353849",
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(8, 0))

        btn_ok = tk.Button(
            btn_row,
            text=submit_txt,
            command=_submit,
            bg=submit_bg,
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=5,
            cursor="hand2",
        )
        btn_ok.pack(side=tk.RIGHT)

        dlg.protocol("WM_DELETE_WINDOW", _close)
        dlg.bind("<Escape>", lambda e: _close())
        for ent in entries:
            ent.bind("<Return>", _submit)

        self.win.update_idletasks()
        dlg.update_idletasks()
        dw = max(430, int(dlg.winfo_reqwidth()))
        dh = max(210, int(dlg.winfo_reqheight()))
        px = self.win.winfo_rootx() + max(20, (self.win.winfo_width() - dw) // 2)
        py = self.win.winfo_rooty() + max(20, (self.win.winfo_height() - dh) // 2)
        dlg.geometry(format_geometry_str(px, py, dw, dh))

        try:
            dlg.deiconify()
            dlg.lift()
            dlg.grab_set()
        except Exception:
            pass

        first_ent = cur_entry or new_entry
        if first_ent is not None:
            try:
                first_ent.focus_set()
            except Exception:
                pass

        self._active_pwd_dlg = dlg
        try:
            dlg.wait_window()
        finally:
            if getattr(self, "_active_pwd_dlg", None) is dlg:
                self._active_pwd_dlg = None

