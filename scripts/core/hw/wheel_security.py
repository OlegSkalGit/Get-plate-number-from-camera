import os
import re
import sys
import shutil
import hashlib
import urllib.parse

_VALID_PIP_PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\],<>=!~ ]*$")
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_https_url(url: str) -> str:
    """Гарантує, що URL має схему https:// та коректний зовнішній хост (захист від downgrade / file:// / loopback)."""
    s = str(url or "").strip()
    parsed = urllib.parse.urlparse(s)
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme.lower() != "https" or not host or host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError(f"Refusing unsafe or non-HTTPS download URL: {s!r}")
    return s


def validate_pip_package_spec(pkg: str) -> str:
    """Відхиляє підозрілі аргументи pip (опції з '-', URL, шляхи) для захисту від ін'єкції прапорців."""
    s = str(pkg or "").strip()
    if not s or s.startswith("-") or "://" in s or "/" in s or "\\" in s or not _VALID_PIP_PKG_RE.match(s):
        raise ValueError(f"Unsafe pip package specifier: {pkg!r}")
    return s


def verify_sha256_file(file_path: str, expected_sha256: str, label: str = "") -> str:
    """
    Fail-closed перевірка SHA-256 контрольної суми файлу.
    Якщо очікувана сума відсутня або невалідна — піднімає RuntimeError.
    """
    exp = str(expected_sha256 or "").strip().lower()
    if not _HEX_SHA256_RE.match(exp):
        raise RuntimeError(f"Missing or invalid SHA-256 digest for {label or os.path.basename(file_path)}")
    h = hashlib.sha256()
    with open(file_path, "rb") as rf:
        while True:
            chunk = rf.read(262144)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != exp:
        raise RuntimeError(f"SHA256 mismatch for {label or os.path.basename(file_path)}")
    return actual


def verify_sha256_digest(actual_hex: str, expected_sha256: str, label: str = ""):
    exp = str(expected_sha256 or "").strip().lower()
    if not _HEX_SHA256_RE.match(exp):
        raise RuntimeError(f"Missing or invalid SHA-256 digest for {label}")
    if str(actual_hex or "").strip().lower() != exp:
        raise RuntimeError(f"SHA256 mismatch for {label}")


def safe_resolve_zip_dest(dest_root: str, member_filename: str) -> str:
    """
    Захист від Zip Slip (Path Traversal) при розпакуванні .whl/.zip:
    відхиляє абсолютні шляхи, диски Windows та компоненти '..' і перевіряє commonpath.
    """
    root_abs = os.path.abspath(dest_root)
    norm_m = str(member_filename or "").replace("\\", "/")
    if norm_m.startswith("/") or (len(norm_m) >= 2 and norm_m[1] == ":"):
        raise ValueError(f"Unsafe absolute archive member path: {member_filename!r}")
    parts = [p for p in norm_m.split("/") if p and p != "."]
    if not parts or any(p == ".." or ":" in p for p in parts):
        raise ValueError(f"Unsafe traversal archive member path: {member_filename!r}")
    dest_p = os.path.abspath(os.path.join(root_abs, *parts))
    if os.path.commonpath([root_abs, dest_p]) != root_abs:
        raise ValueError(f"Archive member escapes target directory: {member_filename!r}")
    return dest_p


def safe_extract_zip_member(zf, member, dest_root: str) -> str:
    dest_p = safe_resolve_zip_dest(dest_root, member.filename)
    os.makedirs(os.path.dirname(dest_p), exist_ok=True)
    with zf.open(member, "r") as src_f, open(dest_p, "wb") as dst_f:
        shutil.copyfileobj(src_f, dst_f, length=262144)
    return dest_p


def merge_nvidia_and_wmi_gpus(nv_gpus: list, wmi_gpus: list) -> list:
    """Єдина функція об'єднання live NVIDIA GPU та WMI GPU (усуває дублювання у 3 місцях)."""
    nv = list(nv_gpus or [])
    wmi = list(wmi_gpus or [])
    gpus = list(nv)
    nv_names = {str(g.get("name") or "").lower() for g in nv}
    for wg in wmi:
        wname = str(wg.get("name") or "").lower()
        if wname not in nv_names and wg.get("vendor") != "NVIDIA":
            gpus.append(wg)
    if not gpus and wmi:
        gpus = list(wmi)
    return gpus


def resolve_system_exe(exe_name: str) -> str:
    """
    Повертає абсолютний шлях системного виконуваного файлу Windows (System32 / NVSMI),
    щоб уникнути PATH/CWD hijacking при викликах powershell.exe та nvidia-smi.exe.
    """
    name_low = str(exe_name or "").strip().lower()
    if sys.platform == "win32":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        if name_low in ("powershell", "powershell.exe"):
            cand = os.path.join(sys_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
            if os.path.isfile(cand):
                return cand
        elif name_low in ("nvidia-smi", "nvidia-smi.exe"):
            for cand in (
                os.path.join(sys_root, "System32", "nvidia-smi.exe"),
                os.path.join(prog_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
            ):
                if os.path.isfile(cand):
                    return cand
            return ""
    found = shutil.which(exe_name)
    return found or ""
