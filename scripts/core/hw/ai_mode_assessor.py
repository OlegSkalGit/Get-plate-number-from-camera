import os
import sys

from scripts.core.hw.wheel_security import merge_nvidia_and_wmi_gpus

try:
    from scripts.core.i18n import tr
except ImportError:
    def tr(key, default=None, **kwargs):
        text = key if default is None else str(default)
        return text.format(**kwargs) if kwargs else text


def assess_ai_modes(base_dir: str, caps: dict = None, live_metrics: dict = None) -> dict:
    """
    Повертає структуровану оцінку всіх режимів AI ('auto', 'cuda', 'directml', 'openvino', 'cpu')
    для поточного ПК: апаратну підтримку, режим із найкращою швидкодією та точний список кроків
    (лише того, що справді потрібно довстановити для вибраного режиму, без перевстановлення наявного).
    """
    from scripts.core import hardware_info as _hw

    caps = caps if isinstance(caps, dict) else {}
    hw_flags = caps.get("hardware_flags") if isinstance(caps.get("hardware_flags"), dict) else {}
    ai_backends = caps.get("ai_backends") if isinstance(caps.get("ai_backends"), dict) else {}

    if isinstance(live_metrics, dict) and ("gpus" in live_metrics or "cpu" in live_metrics):
        gpus = list(live_metrics.get("gpus") or [])
        cpu_info = live_metrics.get("cpu") or {}
        cpu_name = str(cpu_info.get("name") or hw_flags.get("cpu_name") or _hw._read_cpu_name_windows())
        phys = cpu_info.get("physical_cores") or hw_flags.get("cpu_cores")
        logi = cpu_info.get("logical_threads") or hw_flags.get("cpu_threads") or (os.cpu_count() or 4)
        has_nvidia = any(g.get("vendor") == "NVIDIA" for g in gpus)
        has_amd = any(g.get("vendor") == "AMD" for g in gpus)
        has_intel = any(g.get("vendor") == "Intel" for g in gpus) or ("INTEL" in cpu_name.upper())
    elif hw_flags:
        gpus = list(hw_flags.get("gpus") or [])
        cpu_name = str(hw_flags.get("cpu_name") or _hw._read_cpu_name_windows())
        phys = hw_flags.get("cpu_cores")
        logi = hw_flags.get("cpu_threads") or (os.cpu_count() or 4)
        has_nvidia = bool(hw_flags.get("has_nvidia"))
        has_amd = bool(hw_flags.get("has_amd"))
        has_intel = bool(hw_flags.get("has_intel")) or ("INTEL" in cpu_name.upper())
    else:
        gpus = merge_nvidia_and_wmi_gpus(_hw._detect_gpus_nvidia_smi(), _hw._detect_gpus_wmi())
        cpu_name = _hw._read_cpu_name_windows()
        ps_mod = _hw._get_psutil()
        phys = ps_mod.cpu_count(logical=False) if ps_mod is not None else None
        logi = (ps_mod.cpu_count(logical=True) if ps_mod is not None else None) or (os.cpu_count() or 4)
        has_nvidia = any(g.get("vendor") == "NVIDIA" for g in gpus)
        has_amd = any(g.get("vendor") == "AMD" for g in gpus)
        has_intel = any(g.get("vendor") == "Intel" for g in gpus) or ("INTEL" in cpu_name.upper())

    if (ai_backends.get("cuda") or {}).get("supported"):
        has_nvidia = True

    nv_names = [g.get("name", "NVIDIA GPU") for g in gpus if g.get("vendor") == "NVIDIA"]
    gpu_names = [g.get("name", "GPU") for g in gpus]
    has_any_gpu = bool(gpus)

    ort_pkg_raw = str(caps.get("ort_package") or _hw.get_installed_ort_package() or "")
    if ort_pkg_raw in ("не встановлено", "not installed"):
        ort_pkg_raw = ""
    ort_pkg = ort_pkg_raw or tr("hw.ort_not_installed", "not installed")
    ort_loaded_pkg = str(caps.get("ort_loaded_package") or _hw.get_ort_loaded_package() or "")
    ort_restart_req = bool(caps.get("ort_restart_required"))
    installed_ort_map = _hw.list_installed_ort_backends(base_dir)

    cuda_st = (
        caps.get("cuda_libraries")
        if isinstance(caps.get("cuda_libraries"), dict)
        else _hw.check_cuda_libraries_status(base_dir, allow_network=False)
    )
    cuda_major = str(cuda_st.get("cuda_major") or "13")
    cuda_ready = bool(cuda_st.get("ready"))
    cuda_local = bool(cuda_st.get("all_required_in_local"))
    miss_cuda_req = list(cuda_st.get("missing_required") or [])
    if "missing_optional" in cuda_st:
        miss_cuda_opt = list(cuda_st.get("missing_optional") or [])
    else:
        req_set = set(miss_cuda_req)
        miss_cuda_opt = [k for k in (cuda_st.get("missing_any") or []) if k not in req_set]
    msvc_ok = bool(cuda_st.get("msvc_ok", True))

    if has_nvidia:
        best_mode = "cuda"
    elif (sys.platform == "win32" and has_any_gpu) or (ai_backends.get("directml") or {}).get("supported"):
        best_mode = "directml"
    elif (ai_backends.get("openvino") or {}).get("supported"):
        best_mode = "openvino"
    else:
        best_mode = "cpu"

    if (ai_backends.get("cuda") or {}).get("supported"):
        eff_auto = "cuda"
    elif (ai_backends.get("directml") or {}).get("supported"):
        eff_auto = "directml"
    elif (ai_backends.get("openvino") or {}).get("supported"):
        eff_auto = "openvino"
    else:
        eff_auto = "cpu"

    modes = {}

    # 1. NVIDIA CUDA
    cuda_cap = ai_backends.get("cuda") or {}
    cuda_steps = []
    if not has_nvidia:
        cuda_steps.append({
            "done": False,
            "kind": "hw",
            "label": tr("hw.mode.cuda.step_no_gpu", "NVIDIA GPU not detected"),
            "detail": tr("hw.mode.cuda.step_no_gpu_det", "CUDA mode works only on NVIDIA GeForce / RTX / Quadro GPUs."),
        })
        modes["cuda"] = {
            "id": "cuda",
            "short_title": "🚀 CUDA",
            "title": "NVIDIA CUDA GPU",
            "role": tr("hw.mode.role.max_speed", "Max speed"),
            "hw_supported": False,
            "is_best": False,
            "state": "unavailable",
            "badge": tr("hw.mode.badge.no_gpu", "✖ No GPU"),
            "headline": tr("hw.mode.cuda.no_gpu_head", "No NVIDIA GPU was detected on this PC."),
            "steps": cuda_steps,
            "install_plan": {
                "target_mode": "cuda",
                "need_ort_pkg": None,
                "need_cuda_dlls": False,
                "needs_restart": False,
                "can_install": False,
                "action_label": "",
            },
        }
    else:
        cuda_steps.append({
            "done": True,
            "kind": "hw",
            "label": tr(
                "hw.mode.cuda.step_hw_ok",
                "NVIDIA GPU: {gpus}",
                gpus=", ".join(nv_names) if nv_names else tr("hw.mode.detected", "detected"),
            ),
            "detail": tr("hw.mode.cuda.step_hw_ok_det", "CUDA hardware acceleration is supported."),
        })
        need_gpu_ort = ("onnxruntime-gpu" not in installed_ort_map)
        if not need_gpu_ort:
            cuda_steps.append({
                "done": True,
                "kind": "ort",
                "label": tr("hw.mode.cuda.step_ort_ok", "ONNX Runtime package: onnxruntime-gpu already installed"),
                "detail": tr("hw.mode.ort_kept_det", "Existing package is preserved — no reinstall needed."),
            })
        else:
            cuda_steps.append({
                "done": False,
                "kind": "ort",
                "label": tr("hw.mode.cuda.step_ort_need", "Requires 'onnxruntime-gpu' (currently '{pkg}')", pkg=ort_pkg),
                "detail": tr("hw.mode.cuda.step_ort_need_det", "Switches only the ONNX Runtime package without reinstalling other modules."),
            })

        need_cuda_dl = not cuda_ready
        if cuda_ready:
            loc_txt = (
                tr("hw.mode.cuda.loc_local", "in local cuda/ folder")
                if cuda_local
                else tr("hw.mode.cuda.loc_sys", "in system / cuda/")
            )
            opt_miss_note = (
                tr("hw.mode.cuda.opt_miss", " Optionally missing: {miss}.", miss=", ".join(miss_cuda_opt))
                if miss_cuda_opt
                else ""
            )
            cuda_steps.append({
                "done": True,
                "kind": "cuda_dll",
                "label": tr("hw.mode.cuda.step_dll_ok", "CUDA {maj}.x + cuDNN 9 libraries: ready ({loc})", maj=cuda_major, loc=loc_txt),
                "detail": tr("hw.mode.cuda.step_dll_ok_det", "All required DLLs are present.") + opt_miss_note,
            })
        else:
            miss_str = ", ".join(miss_cuda_req) if miss_cuda_req else "CUDA/cuDNN DLL"
            cuda_steps.append({
                "done": False,
                "kind": "cuda_dll",
                "label": tr("hw.mode.cuda.step_dll_need", "Missing CUDA {maj}.x / cuDNN 9 DLLs ({miss})", maj=cuda_major, miss=miss_str),
                "detail": tr("hw.mode.cuda.step_dll_need_det", "Automatically downloaded from PyPI into ./cuda/ (existing DLLs are not re-downloaded)."),
            })

        if not msvc_ok:
            cuda_steps.append({
                "done": False,
                "kind": "info",
                "label": tr("hw.mode.cuda.step_msvc", "Missing VC++ Redistributable (vcruntime140.dll)"),
                "detail": tr("hw.mode.cuda.step_msvc_det", "Installing Microsoft Visual C++ 2015-2022 Redistributable x64 is recommended."),
            })

        cuda_needs_restart = bool(
            (not need_gpu_ort) and cuda_ready and (not cuda_cap.get("supported"))
            and (ort_restart_req or (ort_loaded_pkg and ort_loaded_pkg != "onnxruntime-gpu"))
        )
        if cuda_needs_restart:
            cuda_steps.append({
                "done": False,
                "kind": "restart",
                "label": tr("hw.mode.step_restart", "Application restart required ('{pkg}' is still in memory)", pkg=ort_loaded_pkg or "onnxruntime"),
                "detail": tr("hw.mode.cuda.step_restart_det", "Files on disk are ready — simply restart the application."),
            })

        can_inst_cuda = bool(need_gpu_ort or need_cuda_dl)
        if cuda_cap.get("supported"):
            c_state = "ready"
            c_badge = tr("hw.mode.badge.ready", "✔ Ready")
            c_head = tr("hw.mode.cuda.head_ready", "NVIDIA CUDA is fully ready — highest performance on this PC.")
            c_act = ""
        elif need_gpu_ort or need_cuda_dl:
            c_state = "needs_setup"
            c_badge = tr("hw.mode.cuda.badge_add", "⚙ Add CUDA")
            if need_gpu_ort and need_cuda_dl:
                c_act = tr("hw.mode.cuda.act_install", "⬇ Install CUDA")
                c_head = tr("hw.mode.cuda.head_need_both", "To run CUDA, install onnxruntime-gpu and download missing CUDA DLLs.")
            elif need_cuda_dl:
                c_act = tr("hw.mode.cuda.act_dl_dll", "⬇ Download CUDA DLLs")
                c_head = tr("hw.mode.cuda.head_need_dll", "onnxruntime-gpu is installed — just download missing DLLs into ./cuda/.")
            else:
                c_act = tr("hw.mode.cuda.act_install_ort", "⬇ Install onnxruntime-gpu")
                c_head = tr("hw.mode.cuda.head_need_ort", "CUDA DLLs are ready — just switch package to onnxruntime-gpu.")
        elif cuda_needs_restart:
            c_state = "restart_required"
            c_badge = tr("hw.mode.badge.restart", "⚠ Restart")
            c_head = tr("hw.mode.cuda.head_restart", "Everything needed is already on disk! Restart the app to activate CUDA.")
            c_act = ""
        else:
            c_state = "needs_setup"
            c_badge = tr("hw.mode.badge.check", "⚠ Check")
            c_head = str(cuda_cap.get("reason") or tr("hw.mode.cuda.head_fail", "Failed to initialize CUDA (check NVIDIA driver)."))
            c_act = ""

        modes["cuda"] = {
            "id": "cuda",
            "short_title": "🚀 CUDA",
            "title": "NVIDIA CUDA GPU",
            "role": tr("hw.mode.role.fastest", "Fastest") if best_mode == "cuda" else "NVIDIA GPU",
            "hw_supported": True,
            "is_best": (best_mode == "cuda"),
            "state": c_state,
            "badge": c_badge,
            "headline": c_head,
            "steps": cuda_steps,
            "install_plan": {
                "target_mode": "cuda",
                "need_ort_pkg": "onnxruntime-gpu" if need_gpu_ort else None,
                "need_cuda_dlls": need_cuda_dl,
                "needs_restart": cuda_needs_restart,
                "can_install": can_inst_cuda,
                "action_label": c_act,
            },
        }

    # 2. DirectML (DX12)
    dml_cap = ai_backends.get("directml") or {}
    dml_hw_ok = bool((sys.platform == "win32" and has_any_gpu) or dml_cap.get("supported"))
    dml_steps = []
    if not dml_hw_ok:
        dml_steps.append({
            "done": False,
            "kind": "hw",
            "label": tr("hw.mode.dml.step_no_gpu", "DirectX 12 GPU not detected (or non-Windows OS)"),
            "detail": tr("hw.mode.dml.step_no_gpu_det", "DirectML runs via DirectX 12 on NVIDIA / AMD / Intel GPUs on Windows."),
        })
        modes["directml"] = {
            "id": "directml",
            "short_title": "🎮 DirectML",
            "title": "DirectX 12 GPU (DirectML)",
            "role": "DX12 GPU",
            "hw_supported": False,
            "is_best": False,
            "state": "unavailable",
            "badge": tr("hw.mode.badge.no_gpu", "✖ No GPU"),
            "headline": tr("hw.mode.dml.no_gpu_head", "Hardware DirectX 12 GPU is unavailable."),
            "steps": dml_steps,
            "install_plan": {
                "target_mode": "directml",
                "need_ort_pkg": None,
                "need_cuda_dlls": False,
                "needs_restart": False,
                "can_install": False,
                "action_label": "",
            },
        }
    else:
        dml_steps.append({
            "done": True,
            "kind": "hw",
            "label": tr(
                "hw.mode.dml.step_hw_ok",
                "DX12 GPU: {gpus}",
                gpus=", ".join(gpu_names) if gpu_names else tr("hw.mode.detected", "detected"),
            ),
            "detail": tr("hw.mode.dml.step_hw_ok_det", "Requires no external CUDA libraries — uses DirectX 12 driver."),
        })
        need_dml_ort = ("onnxruntime-directml" not in installed_ort_map)
        if not need_dml_ort:
            dml_steps.append({
                "done": True,
                "kind": "ort",
                "label": tr("hw.mode.dml.step_ort_ok", "ONNX Runtime package: onnxruntime-directml already installed"),
                "detail": tr("hw.mode.ort_saved_det", "Existing package is preserved."),
            })
        else:
            dml_steps.append({
                "done": False,
                "kind": "ort",
                "label": tr("hw.mode.dml.step_ort_need", "Requires 'onnxruntime-directml' (currently '{pkg}')", pkg=ort_pkg),
                "detail": (
                    tr("hw.mode.dml.step_ort_nv_note", "Note: NVIDIA CUDA is usually faster than DirectML.")
                    if has_nvidia
                    else tr("hw.mode.dml.step_ort_no_cuda_note", "Installs in 1 click without CUDA Toolkit.")
                ),
            })

        dml_needs_restart = bool(
            (not need_dml_ort) and (not dml_cap.get("supported"))
            and (ort_restart_req or (ort_loaded_pkg and ort_loaded_pkg != "onnxruntime-directml"))
        )
        if dml_needs_restart:
            dml_steps.append({
                "done": False,
                "kind": "restart",
                "label": tr("hw.mode.step_restart", "Application restart required ('{pkg}' is still in memory)", pkg=ort_loaded_pkg or "onnxruntime"),
                "detail": tr("hw.mode.dml.step_restart_det", "Restart the application to activate DirectML."),
            })

        if dml_cap.get("supported"):
            d_state, d_badge, d_act = "ready", tr("hw.mode.badge.ready", "✔ Ready"), ""
            d_head = tr("hw.mode.dml.head_ready", "DirectML GPU is ready.")
        elif need_dml_ort:
            d_state = "needs_setup"
            d_badge = tr("hw.mode.badge.install", "⚙ Install")
            d_head = tr("hw.mode.dml.head_need_ort", "Switch ONNX Runtime package to 'onnxruntime-directml'.")
            d_act = tr("hw.mode.dml.act_install", "⬇ Install DirectML")
        elif dml_needs_restart:
            d_state, d_badge, d_act = "restart_required", tr("hw.mode.badge.restart", "⚠ Restart"), ""
            d_head = tr("hw.mode.dml.head_restart", "onnxruntime-directml is already on disk — restart the app.")
        else:
            d_state, d_badge, d_act = "needs_setup", tr("hw.mode.badge.check", "⚠ Check"), ""
            d_head = str(dml_cap.get("reason") or tr("hw.mode.dml.head_fail", "DmlExecutionProvider failed to initialize."))

        modes["directml"] = {
            "id": "directml",
            "short_title": "🎮 DirectML",
            "title": "DirectX 12 GPU (DirectML)",
            "role": tr("hw.mode.role.fastest", "Fastest") if best_mode == "directml" else "DX12 GPU",
            "hw_supported": True,
            "is_best": (best_mode == "directml"),
            "state": d_state,
            "badge": d_badge,
            "headline": d_head,
            "steps": dml_steps,
            "install_plan": {
                "target_mode": "directml",
                "need_ort_pkg": "onnxruntime-directml" if need_dml_ort else None,
                "need_cuda_dlls": False,
                "needs_restart": dml_needs_restart,
                "can_install": bool(need_dml_ort),
                "action_label": d_act,
            },
        }

    # 3. Intel OpenVINO
    ov_cap = ai_backends.get("openvino") or {}
    ov_hw_ok = bool(has_intel or ov_cap.get("supported"))
    ov_steps = []
    if not ov_hw_ok:
        ov_steps.append({
            "done": False,
            "kind": "hw",
            "label": tr("hw.mode.ov.step_no_intel", "Non-Intel CPU/GPU ({cpu})", cpu=cpu_name),
            "detail": tr("hw.mode.ov.step_no_intel_det", "OpenVINO is optimized specifically for Intel processors and integrated/discrete graphics."),
        })
        modes["openvino"] = {
            "id": "openvino",
            "short_title": "🧠 OpenVINO",
            "title": "Intel OpenVINO",
            "role": "Intel AI",
            "hw_supported": False,
            "is_best": False,
            "state": "unavailable",
            "badge": tr("hw.mode.badge.intel_only", "✖ Intel only"),
            "headline": tr("hw.mode.ov.no_intel_head", "Intel hardware platform not detected."),
            "steps": ov_steps,
            "install_plan": {
                "target_mode": "openvino",
                "need_ort_pkg": None,
                "need_cuda_dlls": False,
                "needs_restart": False,
                "can_install": False,
                "action_label": "",
            },
        }
    else:
        ov_steps.append({
            "done": True,
            "kind": "hw",
            "label": tr("hw.mode.ov.step_hw_ok", "Intel platform: {cpu}", cpu=cpu_name),
            "detail": tr("hw.mode.ov.step_hw_ok_det", "Supports Intel OpenVINO acceleration."),
        })
        need_ov_ort = ("onnxruntime-openvino" not in installed_ort_map)
        if not need_ov_ort:
            ov_steps.append({
                "done": True,
                "kind": "ort",
                "label": tr("hw.mode.ov.step_ort_ok", "ONNX Runtime package: onnxruntime-openvino already installed"),
                "detail": tr("hw.mode.ort_saved_det", "Existing package is preserved."),
            })
        else:
            ov_steps.append({
                "done": False,
                "kind": "ort",
                "label": tr("hw.mode.ov.step_ort_need", "Requires 'onnxruntime-openvino' (currently '{pkg}')", pkg=ort_pkg),
                "detail": tr("hw.mode.ov.step_ort_need_det", "Optimizes execution on Intel CPU / iGPU."),
            })
        ov_needs_restart = bool(
            (not need_ov_ort) and (not ov_cap.get("supported"))
            and (ort_restart_req or (ort_loaded_pkg and ort_loaded_pkg != "onnxruntime-openvino"))
        )
        if ov_needs_restart:
            ov_steps.append({
                "done": False,
                "kind": "restart",
                "label": tr("hw.mode.step_restart", "Application restart required ('{pkg}' is still in memory)", pkg=ort_loaded_pkg or "onnxruntime"),
                "detail": tr("hw.mode.ov.step_restart_det", "Restart the application to activate OpenVINO."),
            })
        if ov_cap.get("supported"):
            o_state, o_badge, o_act = "ready", tr("hw.mode.badge.ready", "✔ Ready"), ""
            o_head = tr("hw.mode.ov.head_ready", "Intel OpenVINO is ready.")
        elif need_ov_ort:
            o_state, o_badge = "needs_setup", tr("hw.mode.badge.install", "⚙ Install")
            o_act = tr("hw.mode.ov.act_install", "⬇ Install OpenVINO")
            o_head = tr("hw.mode.ov.head_need_ort", "Requires package 'onnxruntime-openvino'.")
        elif ov_needs_restart:
            o_state, o_badge, o_act = "restart_required", tr("hw.mode.badge.restart", "⚠ Restart"), ""
            o_head = tr("hw.mode.ov.head_restart", "onnxruntime-openvino is already on disk — restart the app.")
        else:
            o_state, o_badge, o_act = "needs_setup", tr("hw.mode.badge.check", "⚠ Check"), ""
            o_head = str(ov_cap.get("reason") or tr("hw.mode.ov.head_fail", "OpenVINOExecutionProvider failed to initialize."))

        modes["openvino"] = {
            "id": "openvino",
            "short_title": "🧠 OpenVINO",
            "title": "Intel OpenVINO",
            "role": tr("hw.mode.role.fastest", "Fastest") if best_mode == "openvino" else "Intel AI",
            "hw_supported": True,
            "is_best": (best_mode == "openvino"),
            "state": o_state,
            "badge": o_badge,
            "headline": o_head,
            "steps": ov_steps,
            "install_plan": {
                "target_mode": "openvino",
                "need_ort_pkg": "onnxruntime-openvino" if need_ov_ort else None,
                "need_cuda_dlls": False,
                "needs_restart": ov_needs_restart,
                "can_install": bool(need_ov_ort),
                "action_label": o_act,
            },
        }

    # 4. CPU (ніколи не видаляє GPU-пакети!)
    has_any_ort = bool(ort_pkg_raw or installed_ort_map)
    cores_s = tr("hw.mode.cpu.cores_fmt", "{phys}c / {logi}t", phys=phys or "?", logi=logi or "?")
    cpu_steps = [
        {
            "done": True,
            "kind": "hw",
            "label": tr("hw.mode.cpu.step_hw", "Processor: {cpu} ({cores})", cpu=cpu_name, cores=cores_s),
            "detail": tr("hw.mode.cpu.step_hw_det", "Universal baseline mode for any computer."),
        }
    ]
    if has_any_ort:
        cpu_steps.append({
            "done": True,
            "kind": "ort",
            "label": tr("hw.mode.cpu.step_ort_ok", "Package '{pkg}' already supports CPUExecutionProvider", pkg=ort_pkg),
            "detail": tr("hw.mode.cpu.step_ort_ok_det", "No need to remove or reinstall GPU/DirectML libraries."),
        })
        if best_mode != "cpu":
            best_title = modes[best_mode]["title"]
            cpu_steps.append({
                "done": True,
                "kind": "info",
                "label": tr("hw.mode.cpu.step_tip", "Tip: {best} is faster on this PC", best=best_title),
                "detail": tr("hw.mode.cpu.step_tip_det", "CPU uses less GPU memory (VRAM) but processes frames slower than GPU."),
            })
        cpu_state, cpu_badge, cpu_act = ("ready", tr("hw.mode.badge.ready", "✔ Ready"), "")
        cpu_head = tr("hw.mode.cpu.head_ready", "CPU mode is ready (installed GPU packages remain intact).")
    else:
        cpu_steps.append({
            "done": False,
            "kind": "ort",
            "label": tr("hw.mode.cpu.step_ort_missing", "Package 'onnxruntime' is missing in environment"),
            "detail": tr("hw.mode.cpu.step_ort_missing_det", "Base onnxruntime package must be installed."),
        })
        cpu_state = "needs_setup"
        cpu_badge = tr("hw.mode.badge.install", "⚙ Install")
        cpu_act = tr("hw.mode.cpu.act_install", "⬇ Install onnxruntime")
        cpu_head = tr("hw.mode.cpu.head_missing", "Base onnxruntime package is missing.")

    modes["cpu"] = {
        "id": "cpu",
        "short_title": tr("hw.mode.cpu.short_title", "🖥 CPU"),
        "title": tr("hw.mode.cpu.title", "Processor (CPU)"),
        "role": tr("hw.mode.role.fastest", "Fastest") if best_mode == "cpu" else tr("hw.mode.role.compatible", "Compatible"),
        "hw_supported": True,
        "is_best": (best_mode == "cpu"),
        "state": cpu_state,
        "badge": cpu_badge,
        "headline": cpu_head,
        "steps": cpu_steps,
        "install_plan": {
            "target_mode": "cpu",
            "need_ort_pkg": None if has_any_ort else "onnxruntime",
            "need_cuda_dlls": False,
            "needs_restart": False,
            "can_install": bool(not has_any_ort),
            "action_label": cpu_act,
        },
    }

    # 5. AUTO (автовибір найкращого доступного)
    best_info = modes[best_mode]
    best_plan = best_info["install_plan"]
    auto_steps = [
        {
            "done": True,
            "kind": "info",
            "label": tr("hw.mode.auto.step_cur", "AUTO currently uses: {cur}", cur=modes[eff_auto]["title"]),
            "detail": tr("hw.mode.auto.step_cur_det", "Priority: CUDA → DirectML → OpenVINO → CPU."),
        }
    ]
    if best_mode != eff_auto and best_info["state"] in ("needs_setup", "restart_required"):
        if best_info["state"] == "restart_required":
            auto_steps.append({
                "done": False,
                "kind": "restart",
                "label": tr("hw.mode.auto.step_restart", "Optimal {best} is installed — restart required", best=best_info["title"]),
                "detail": tr("hw.mode.auto.step_restart_det", "After restart, AUTO will automatically switch to it."),
            })
            auto_head = tr("hw.mode.auto.head_restart", "AUTO ready (currently {eff}, after restart — {best}).", eff=eff_auto.upper(), best=best_mode.upper())
            auto_badge = tr("hw.mode.badge.restart", "⚠ Restart")
            auto_state = "restart_required"
            auto_install_plan = {
                "target_mode": best_mode,
                "need_ort_pkg": None,
                "need_cuda_dlls": False,
                "needs_restart": True,
                "can_install": False,
                "action_label": "",
            }
        else:
            for st_item in best_info["steps"]:
                if not st_item.get("done"):
                    auto_steps.append(dict(st_item))
            auto_head = tr("hw.mode.auto.head_can_faster", "AUTO currently uses {eff}; you can enable faster {best} in 1 click.", eff=eff_auto.upper(), best=best_mode.upper())
            auto_badge = tr("hw.mode.badge.working", "✔ Working")
            auto_state = "ready"
            auto_install_plan = {
                **best_plan,
                "action_label": tr("hw.mode.auto.act_enable_best", "⬇ Enable {short} for AUTO", short=best_info["short_title"]) if best_plan.get("can_install") else "",
            }
    else:
        auto_steps.append({
            "done": True,
            "kind": "hw",
            "label": tr("hw.mode.auto.step_opt", "Optimal accelerator ({best}) is already active", best=best_info["title"]),
            "detail": tr("hw.mode.auto.step_opt_det", "Nothing extra needs to be installed or reinstalled."),
        })
        auto_head = tr("hw.mode.auto.head_opt", "AUTO is active with maximum speed ({eff}).", eff=eff_auto.upper())
        auto_badge = tr("hw.mode.badge.ready", "✔ Ready")
        auto_state = "ready"
        auto_install_plan = {
            "target_mode": best_mode,
            "need_ort_pkg": None,
            "need_cuda_dlls": False,
            "needs_restart": False,
            "can_install": False,
            "action_label": "",
        }

    modes["auto"] = {
        "id": "auto",
        "short_title": tr("hw.mode.auto.short_title", "⚡ Auto"),
        "title": tr("hw.mode.auto.title", "Auto-select (AUTO)"),
        "role": tr("hw.mode.auto.role", "Now {eff}", eff=eff_auto.upper()),
        "hw_supported": True,
        "is_best": False,
        "state": auto_state,
        "badge": auto_badge,
        "headline": auto_head,
        "steps": auto_steps,
        "install_plan": auto_install_plan,
    }

    concrete_order = ("cuda", "directml", "openvino", "cpu")
    sup_concrete = [k for k in concrete_order if (modes.get(k) or {}).get("hw_supported")]
    n_sup = len(sup_concrete)

    for k in concrete_order:
        m = modes[k]
        hw_ok = bool(m.get("hw_supported"))
        st = str(m.get("state") or "unavailable")
        plan = m.get("install_plan") or {}
        if not hw_ok:
            m["speed_rank"] = None
            m["speed_tile"] = tr("hw.tile.speed.unsupported", "🚫 Not supported")
            m["support_level"] = "none"
            m["support_label"] = tr("hw.tile.sup_label.none", "Not supported by this PC")
            if k == "cuda":
                m["support_badge"] = tr("hw.tile.sup_badge.no_nv", "✖ No NVIDIA")
                m["speed_detail"] = tr("hw.tile.cuda.speed_det_unavail", "Unavailable — requires discrete or mobile NVIDIA GPU")
                m["tile_hint"] = tr("hw.tile.cuda.hint_unavail", "NVIDIA GPUs only")
                m["pros"] = [
                    tr("hw.tile.cuda.pro_unavail", "On compatible NVIDIA PCs delivers top AI speed (≈5–15× faster than CPU)"),
                ]
                m["cons"] = [
                    tr("hw.tile.cuda.con_unavail_1", "Not supported on this PC: NVIDIA GPU not detected"),
                    tr("hw.tile.cuda.con_unavail_2", "Works exclusively with NVIDIA drivers and GPUs"),
                ]
            elif k == "directml":
                m["support_badge"] = tr("hw.tile.sup_badge.no_gpu", "✖ No GPU")
                m["speed_detail"] = tr("hw.tile.dml.speed_det_unavail", "Unavailable — DirectX 12 GPU not detected")
                m["tile_hint"] = tr("hw.tile.dml.hint_unavail", "DX12 GPU required")
                m["pros"] = [
                    tr("hw.tile.dml.pro_unavail", "On Windows GPUs provides 3–8× speedup without CUDA DLLs"),
                ]
                m["cons"] = [
                    tr("hw.tile.dml.con_unavail", "Not supported on this PC: DirectX 12 graphics adapter not found"),
                ]
            else:
                m["support_badge"] = tr("hw.tile.sup_badge.intel_only", "✖ Intel only")
                m["speed_detail"] = tr("hw.tile.ov.speed_det_unavail", "Unavailable — CPU/GPU is not Intel")
                m["tile_hint"] = tr("hw.tile.ov.hint_unavail", "Intel CPU/iGPU only")
                m["pros"] = [
                    tr("hw.tile.ov.pro_unavail", "Provides moderate speedup on Intel platforms without a discrete GPU"),
                ]
                m["cons"] = [
                    tr("hw.tile.ov.con_unavail", "Not supported on this PC: detected '{cpu}' (non-Intel)", cpu=cpu_name),
                ]
            continue

        rank = sup_concrete.index(k) + 1
        m["speed_rank"] = rank
        is_best_m = bool(m.get("is_best"))
        m["support_level"] = "full" if st == "ready" else ("restart" if st == "restart_required" else "partial")

        if st == "ready":
            m["support_badge"] = tr("hw.tile.sup_badge.full", "✔ Full support")
            m["support_label"] = tr("hw.tile.sup_label.full", "Full support — everything installed and ready")
        elif st == "restart_required":
            m["support_badge"] = tr("hw.mode.badge.restart", "⚠ Restart")
            m["support_label"] = tr("hw.tile.sup_label.restart", "All files are on disk — restart the app to activate")
        elif k == "cuda" and plan.get("need_ort_pkg") and plan.get("need_cuda_dlls"):
            m["support_badge"] = tr("hw.tile.sup_badge.pkg_cuda", "⚙ Pkg + CUDA")
            m["support_label"] = tr("hw.tile.sup_label.pkg_cuda", "Hardware supported — need onnxruntime-gpu and CUDA DLLs")
        elif k == "cuda" and plan.get("need_cuda_dlls"):
            m["support_badge"] = tr("hw.mode.cuda.badge_add", "⚙ Add CUDA")
            m["support_label"] = tr("hw.tile.sup_label.add_cuda", "Hardware supported — download CUDA / cuDNN DLLs to ./cuda/")
        elif plan.get("need_ort_pkg"):
            m["support_badge"] = tr("hw.tile.sup_badge.need_pkg", "⚙ Need pkg")
            m["support_label"] = tr("hw.tile.sup_label.need_pkg", "Hardware supported — requires '{pkg}' package", pkg=plan["need_ort_pkg"])
        else:
            m["support_badge"] = tr("hw.mode.badge.check", "⚠ Check")
            m["support_label"] = str(m.get("headline") or tr("hw.tile.sup_label.check_drv", "Requires driver check"))

        if k == "cuda":
            m["speed_tile"] = tr("hw.tile.speed.fastest", "🏆 #1 Fastest")
            m["speed_detail"] = tr("hw.tile.cuda.speed_det", "#1 Fastest mode (≈ 5–15× faster than CPU on RTX / GeForce GPU)")
            m["tile_hint"] = tr("hw.tile.cuda.hint", "+ Max FPS | − CUDA DLLs")
            m["pros"] = [
                tr("hw.tile.cuda.pro_1", "Highest frame processing speed on this PC (≈5–15× faster than CPU) and minimal latency"),
                tr("hw.tile.cuda.pro_2", "Nearly completely offloads CPU when running 2+ cameras and multiple AI modules"),
            ]
            m["cons"] = [
                tr("hw.tile.cuda.con_1", "Works only on NVIDIA GPUs"),
                (
                    tr("hw.tile.cuda.con_2_setup", "Requires onnxruntime-gpu and CUDA/cuDNN (~1.5 GB in ./cuda/) — auto-installed on selection")
                    if st != "ready"
                    else tr("hw.tile.cuda.con_2_ready", "Uses some VRAM and ~1.5 GB disk space for CUDA/cuDNN DLLs in ./cuda/")
                ),
            ]
        elif k == "directml":
            m["speed_tile"] = (
                tr("hw.tile.speed.fastest", "🏆 #1 Fastest")
                if is_best_m
                else tr("hw.tile.speed.fast", "⚡ #{rank} Fast", rank=rank)
            )
            m["speed_detail"] = (
                tr("hw.tile.dml.speed_det_best", "#1 Fastest mode on this PC (≈ 3–8× faster than CPU via DirectX 12)")
                if is_best_m
                else tr("hw.tile.dml.speed_det_rank", "#{rank} Fast on GPU (≈ 3–8× faster than CPU, ~15–35% slower than CUDA)", rank=rank)
            )
            m["tile_hint"] = (
                tr("hw.tile.dml.hint_nv", "+ No CUDA | − Slower than CUDA")
                if has_nvidia
                else tr("hw.tile.dml.hint_other", "+ No CUDA | + Fast GPU")
            )
            m["pros"] = [
                tr("hw.tile.dml.pro_1", "Runs via DirectX 12 on NVIDIA, AMD and Intel GPUs without downloading CUDA DLLs"),
                tr("hw.tile.dml.pro_2", "Much faster and lighter on CPU than processor-only mode"),
            ]
            m["cons"] = [
                (
                    tr("hw.tile.dml.con_1_nv", "On NVIDIA GPUs typically ~15–35% slower than CUDA")
                    if has_nvidia
                    else tr("hw.tile.dml.con_1_other", "Slightly slower than dedicated CUDA under heavy load")
                ),
                (
                    tr("hw.tile.dml.con_2_setup", "Switches package to 'onnxruntime-directml' (replaces current ORT package; restart required)")
                    if st != "ready"
                    else tr("hw.tile.dml.con_2_ready", "Uses shared Windows DirectX 12 pipeline (shares GPU with games or heavy video)")
                ),
            ]
        elif k == "openvino":
            m["speed_tile"] = (
                tr("hw.tile.speed.fastest", "🏆 #1 Fastest")
                if is_best_m
                else tr("hw.tile.speed.medium", "◐ #{rank} Medium", rank=rank)
            )
            m["speed_detail"] = (
                tr("hw.tile.ov.speed_det_best", "#1 Fastest on this PC (Intel CPU/iGPU optimization — ≈ 1.5–3× faster than plain CPU)")
                if is_best_m
                else tr("hw.tile.ov.speed_det_rank", "#{rank} Medium speed (≈ 1.5–3× faster than CPU, much slower than GPU CUDA / DirectML)", rank=rank)
            )
            m["tile_hint"] = tr("hw.tile.ov.hint", "+ No dGPU | − Slower than GPU")
            m["pros"] = [
                tr("hw.tile.ov.pro_1", "Accelerates models on Intel CPUs and Intel UHD/Iris/Arc integrated graphics without CUDA DLLs"),
                tr("hw.tile.ov.pro_2", "Lower CPU load compared to standard CPU mode"),
            ]
            m["cons"] = [
                (
                    tr("hw.tile.ov.con_1_gpu", "Noticeably slower than discrete GPUs via CUDA or DirectML")
                    if (has_nvidia or has_any_gpu)
                    else tr("hw.tile.ov.con_1_igpu", "Speed is limited by integrated Intel graphics")
                ),
                tr("hw.tile.ov.con_2", "Works only on Intel platforms and requires 'onnxruntime-openvino' package"),
            ]
        else:  # cpu
            m["speed_tile"] = (
                tr("hw.tile.speed.slowest", "🐢 #{rank} Slowest", rank=rank)
                if n_sup > 1
                else tr("hw.tile.speed.base_cpu", "🖥 Base CPU")
            )
            m["speed_detail"] = (
                tr("hw.tile.cpu.speed_det_rank", "#{rank} Slowest mode (baseline 1× speed — significantly behind GPU)", rank=rank)
                if n_sup > 1
                else tr("hw.tile.cpu.speed_det_only", "Baseline processor mode (1× — no hardware GPU acceleration on this PC)")
            )
            m["tile_hint"] = (
                tr("hw.tile.cpu.hint_multi", "+ Stable | − 1× slow")
                if n_sup > 1
                else tr("hw.tile.cpu.hint_only", "+ Stable | − No GPU")
            )
            m["pros"] = [
                tr("hw.tile.cpu.pro_1", "Maximum compatibility — runs reliably on any PC without GPU drivers"),
                tr("hw.tile.cpu.pro_2", "Uses zero VRAM; existing GPU packages and CUDA DLLs remain intact on disk"),
            ]
            m["cons"] = [
                (
                    tr("hw.tile.cpu.con_1_multi", "Slowest processing mode (baseline 1× speed)")
                    if n_sup > 1
                    else tr("hw.tile.cpu.con_1_only", "No GPU hardware acceleration on this PC (1× speed)")
                ),
                tr("hw.tile.cpu.con_2", "High CPU usage and lower FPS when running several cameras simultaneously"),
            ]

    eff_info = modes.get(eff_auto) or modes["cpu"]
    best_info = modes.get(best_mode) or modes["cpu"]
    eff_rank = eff_info.get("speed_rank") or 1
    auto_opt = (eff_auto == best_mode and best_info.get("state") == "ready")
    auto_m = modes["auto"]
    auto_m["speed_rank"] = eff_rank
    if auto_opt:
        if best_mode == "cpu" and n_sup <= 1:
            auto_m["speed_tile"] = tr("hw.tile.auto.speed_cpu", "→ CPU (base)")
            auto_m["speed_detail"] = tr("hw.tile.auto.speed_det_cpu", "Running via Processor (CPU) — no hardware GPU detected on this PC")
            auto_m["support_level"] = "full"
            auto_m["support_badge"] = tr("hw.tile.sup_badge.full", "✔ Full support")
            auto_m["support_label"] = tr("hw.tile.auto.sup_lbl_cpu", "Full support (CPU is the only available backend on this PC)")
            auto_m["tile_hint"] = tr("hw.tile.cpu.hint_only", "+ Stable | − No GPU")
        else:
            auto_m["speed_tile"] = f"→ {eff_auto.upper()} (#{eff_rank})"
            auto_m["speed_detail"] = tr(
                "hw.tile.auto.speed_det_opt",
                "Running via #{rank} Fastest ({title}) — maximum performance",
                rank=eff_rank,
                title=eff_info["title"],
            )
            auto_m["support_level"] = "full"
            auto_m["support_badge"] = tr("hw.tile.sup_badge.full", "✔ Full support")
            auto_m["support_label"] = tr("hw.tile.auto.sup_lbl_opt", "Full support — fastest backend for this PC selected automatically")
            auto_m["tile_hint"] = tr("hw.tile.auto.hint_opt", "+ Picks best GPU")
    elif auto_m["state"] == "restart_required":
        auto_m["speed_tile"] = f"→ {eff_auto.upper()} (#{eff_rank})"
        auto_m["speed_detail"] = tr(
            "hw.tile.auto.speed_det_restart",
            "Temporarily {eff} (#{rank}); after restart will switch to {best} (#1)",
            eff=eff_auto.upper(),
            rank=eff_rank,
            best=best_info["title"],
        )
        auto_m["support_level"] = "restart"
        auto_m["support_badge"] = tr("hw.mode.badge.restart", "⚠ Restart")
        auto_m["support_label"] = tr("hw.tile.auto.sup_lbl_restart", "Optimal mode installed on disk — restart required")
        auto_m["tile_hint"] = tr("hw.tile.auto.hint_restart", "Restart → {best}", best=best_mode.upper())
    else:
        auto_m["speed_tile"] = f"⚠ → {eff_auto.upper()} (#{eff_rank})"
        auto_m["speed_detail"] = tr(
            "hw.tile.auto.speed_det_partial",
            "Currently using {cur} (#{rank}), while faster {best} (#1) is available",
            cur=eff_info["title"],
            rank=eff_rank,
            best=best_info["title"],
        )
        auto_m["support_level"] = "partial"
        auto_m["support_badge"] = tr("hw.tile.auto.sup_badge_cur", "⚡ Now {eff}", eff=eff_auto.upper())
        auto_m["support_label"] = tr(
            "hw.tile.auto.sup_lbl_partial",
            "Running on {eff}; faster {best} is not activated yet",
            eff=eff_auto.upper(),
            best=best_mode.upper(),
        )
        auto_m["tile_hint"] = tr("hw.tile.auto.hint_partial", "− Can be faster ({best})", best=best_mode.upper())
    auto_m["pros"] = [
        tr("hw.tile.auto.pro_1", "Automatically runs the fastest ready accelerator by priority: CUDA → DirectML → OpenVINO → CPU"),
        tr("hw.tile.auto.pro_2", "Automatically falls back to CPU if the GPU provider is temporarily unavailable"),
    ]
    auto_m["cons"] = [
        (
            tr("hw.tile.auto.con_opt", "No downsides — already running in the fastest mode for your PC")
            if auto_opt
            else tr(
                "hw.tile.auto.con_partial",
                "AUTO itself does not download missing libraries — while '{pkg}' is installed, it uses {eff} instead of faster {best}",
                pkg=ort_pkg,
                eff=eff_auto.upper(),
                best=best_mode.upper(),
            )
        ),
    ]

    return {
        "best_mode": best_mode,
        "effective_auto_mode": eff_auto,
        "ort_package": ort_pkg,
        "ort_loaded_package": ort_loaded_pkg,
        "ort_restart_required": ort_restart_req,
        "frozen": False,
        "modes": modes,
    }
