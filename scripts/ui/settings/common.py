import re
from scripts.core.i18n import tr

EVT_TREE_SELECT = "<<TreeviewSelect>>"


def _get_ai_backend_choices() -> list:
    return [
        ("cpu", tr("ui.settings.choice.ai.cpu", "CPU (CPUExecutionProvider — default, maximum compatibility)")),
        ("auto", tr("ui.settings.choice.ai.auto", "AUTO (auto-select best available accelerator)")),
        ("directml", tr("ui.settings.choice.ai.directml", "DirectML GPU (DX12 — NVIDIA / AMD / Intel)")),
        ("cuda", tr("ui.settings.choice.ai.cuda", "NVIDIA CUDA GPU (fastest speed on RTX / GeForce)")),
        ("openvino", tr("ui.settings.choice.ai.openvino", "Intel OpenVINO (Intel CPU / iGPU)")),
    ]


def _get_hw_decode_choices() -> list:
    return [
        ("cpu", tr("ui.settings.choice.dec.cpu", "cpu — Standard CPU decoder (most reliable)")),
        ("auto", tr("ui.settings.choice.dec.auto", "auto — Auto-select GPU hardware decoder (CPU fallback)")),
        ("d3d11va", tr("ui.settings.choice.dec.d3d11va", "d3d11va — Windows Direct3D 11 GPU decoder")),
        ("cuda", tr("ui.settings.choice.dec.cuda", "cuda — NVIDIA NVDEC GPU decoder")),
        ("qsv", tr("ui.settings.choice.dec.qsv", "qsv — Intel QuickSync decoder")),
    ]


def _get_resize_choices() -> list:
    return [
        ("linear", tr("ui.settings.choice.resize.linear", "linear / area — Optimal balance of speed and clarity")),
        ("nearest", tr("ui.settings.choice.resize.nearest", "nearest — Lowest CPU load")),
        ("lanczos", tr("ui.settings.choice.resize.lanczos", "lanczos — Maximum sharpness (higher CPU load)")),
    ]


def _get_grid_mode_choices() -> list:
    return [
        ("auto", tr("ui.settings.choice.grid.auto", "auto")),
        ("manual", tr("ui.settings.choice.grid.manual", "manual")),
    ]


def _clamp_int(val, default, min_v, max_v):
    try:
        v = int(round(float(str(val).replace(",", ".").strip())))
        return max(int(min_v), min(int(max_v), v))
    except Exception:
        return int(default)


def _clamp_float(val, default, min_v, max_v):
    try:
        v = float(str(val).replace(",", ".").strip())
        return max(float(min_v), min(float(max_v), v))
    except Exception:
        return float(default)


def _matches_condition(cond_dict: dict, values_map: dict) -> bool:
    if not isinstance(cond_dict, dict) or not cond_dict:
        return False
    for k, expected in cond_dict.items():
        actual = values_map.get(k)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


def _contrast_fg_for_hex(hex_color: str) -> str:
    """Повертає '#000000' або '#ffffff' для максимального контрасту тексту поверх hex-кольору."""
    c = str(hex_color or "").strip()
    if not re.match(r"^#[0-9a-fA-F]{6}$", c):
        return "#ffffff"
    r = int(c[1:3], 16)
    g = int(c[3:5], 16)
    b = int(c[5:7], 16)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "#000000" if luminance > 140.0 else "#ffffff"
