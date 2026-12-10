import os
import sys
import hmac
import json
import time
import atexit
import ctypes
import base64
import hashlib
import secrets
import threading
from ctypes import wintypes

KDF_NAME = "pbkdf2_sha256"
KDF_SCRYPT = "scrypt"
DEFAULT_KDF_ITERS = 600_000
MIN_KDF_ITERS = 10_000
MAX_KDF_ITERS = 5_000_000

SCRYPT_DEFAULT_N = 1 << 15  # 32768 (~32 MB RAM)
SCRYPT_DEFAULT_R = 8
SCRYPT_DEFAULT_P = 1
SCRYPT_MAXMEM = 64 * 1024 * 1024

ENC_PREFIX_GCM = "enc:v1:"
ENC_PREFIX_GCM_V2 = "enc:v2:"
ENC_PREFIX_FALLBACK = "enc:s1:"
ENC_PREFIX_FALLBACK_V2 = "enc:s2:"

_AAD_V1 = b"anpr:source:v1"
_AAD_V2_PREFIX = b"anpr:source:v2:"
_AAD_S1 = b"anpr:source:s1"
_AAD_S2_PREFIX = b"anpr:source:s2:"

_HAS_SCRYPT = hasattr(hashlib, "scrypt")


def is_encrypted_source(value: str) -> bool:
    s = str(value or "").strip()
    return (
        s.startswith(ENC_PREFIX_GCM_V2)
        or s.startswith(ENC_PREFIX_GCM)
        or s.startswith(ENC_PREFIX_FALLBACK_V2)
        or s.startswith(ENC_PREFIX_FALLBACK)
    )


def _derive_keys(master_key: bytes) -> tuple[bytes, bytes]:
    verifier = hmac.new(master_key, b"anpr-auth-verify-v1", hashlib.sha256).digest()
    enc_key = hmac.new(master_key, b"anpr-source-enc-v1", hashlib.sha256).digest()
    return verifier, enc_key


def _derive_cfg_mac_key(enc_key: bytes) -> bytes:
    return hmac.new(enc_key, b"anpr-cfg-integrity-v1", hashlib.sha256).digest()


def _normalize_scrypt_params(raw_auth: dict) -> tuple[int, int, int]:
    try:
        n_val = int(raw_auth.get("scrypt_n", SCRYPT_DEFAULT_N))
    except Exception:
        n_val = SCRYPT_DEFAULT_N
    # n must be a power of 2 in a safe bounded range [2^12 .. 2^17]
    if n_val < (1 << 12) or n_val > (1 << 17) or (n_val & (n_val - 1)) != 0:
        n_val = SCRYPT_DEFAULT_N
    try:
        r_val = int(raw_auth.get("scrypt_r", SCRYPT_DEFAULT_R))
    except Exception:
        r_val = SCRYPT_DEFAULT_R
    r_val = max(1, min(16, r_val))
    try:
        p_val = int(raw_auth.get("scrypt_p", SCRYPT_DEFAULT_P))
    except Exception:
        p_val = SCRYPT_DEFAULT_P
    p_val = max(1, min(8, p_val))
    return n_val, r_val, p_val


def normalize_auth_cfg(raw_auth: dict) -> dict:
    if not isinstance(raw_auth, dict) or not bool(raw_auth.get("enabled", False)):
        return {"enabled": False}

    kdf = str(raw_auth.get("kdf") or KDF_NAME).strip().lower() or KDF_NAME
    salt = str(raw_auth.get("salt") or "").strip()
    verifier = str(raw_auth.get("verifier") or "").strip()
    cfg_mac = str(raw_auth.get("cfg_mac") or "").strip()

    if kdf == KDF_SCRYPT:
        n_val, r_val, p_val = _normalize_scrypt_params(raw_auth)
        out = {
            "enabled": True,
            "kdf": KDF_SCRYPT,
            "scrypt_n": n_val,
            "scrypt_r": r_val,
            "scrypt_p": p_val,
            "salt": salt,
            "verifier": verifier,
        }
        if cfg_mac:
            out["cfg_mac"] = cfg_mac
        return out

    try:
        iters = int(raw_auth.get("iterations", DEFAULT_KDF_ITERS))
    except Exception:
        iters = DEFAULT_KDF_ITERS
    iters = max(MIN_KDF_ITERS, min(MAX_KDF_ITERS, iters))

    out = {
        "enabled": True,
        "kdf": kdf,
        "iterations": iters,
        "salt": salt,
        "verifier": verifier,
    }
    if cfg_mac:
        out["cfg_mac"] = cfg_mac
    return out


def create_auth_material(
    password: str,
    iterations: int = DEFAULT_KDF_ITERS,
    kdf: str | None = None,
) -> tuple[dict, bytes]:
    if not isinstance(password, str) or password.strip() == "":
        raise ValueError("Password must be a non-empty string")
    salt = secrets.token_bytes(16)
    chosen_kdf = (str(kdf).strip().lower() if kdf else (KDF_SCRYPT if _HAS_SCRYPT else KDF_NAME))

    if chosen_kdf == KDF_SCRYPT and _HAS_SCRYPT:
        master = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=SCRYPT_DEFAULT_N,
            r=SCRYPT_DEFAULT_R,
            p=SCRYPT_DEFAULT_P,
            maxmem=SCRYPT_MAXMEM,
            dklen=32,
        )
        verifier, enc_key = _derive_keys(master)
        auth_cfg = {
            "enabled": True,
            "kdf": KDF_SCRYPT,
            "scrypt_n": SCRYPT_DEFAULT_N,
            "scrypt_r": SCRYPT_DEFAULT_R,
            "scrypt_p": SCRYPT_DEFAULT_P,
            "salt": base64.b64encode(salt).decode("ascii"),
            "verifier": base64.b64encode(verifier).decode("ascii"),
        }
        return auth_cfg, enc_key

    iters = max(MIN_KDF_ITERS, min(MAX_KDF_ITERS, int(iterations)))
    master = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters, dklen=32)
    verifier, enc_key = _derive_keys(master)
    auth_cfg = {
        "enabled": True,
        "kdf": KDF_NAME,
        "iterations": iters,
        "salt": base64.b64encode(salt).decode("ascii"),
        "verifier": base64.b64encode(verifier).decode("ascii"),
    }
    return auth_cfg, enc_key


def verify_and_derive(password: str, auth_cfg: dict) -> tuple[bool, bytes | None]:
    if not isinstance(password, str) or password == "":
        return False, None
    norm = normalize_auth_cfg(auth_cfg)
    if not norm.get("enabled"):
        return False, None
    kdf = norm.get("kdf")
    if kdf not in (KDF_NAME, KDF_SCRYPT):
        return False, None
    try:
        salt = base64.b64decode(norm["salt"].encode("ascii"), validate=True)
        expected_verifier = base64.b64decode(norm["verifier"].encode("ascii"), validate=True)
    except Exception:
        return False, None
    if len(salt) < 8 or len(expected_verifier) != 32:
        return False, None

    if kdf == KDF_SCRYPT:
        if not _HAS_SCRYPT:
            return False, None
        n_val, r_val, p_val = _normalize_scrypt_params(norm)
        try:
            master = hashlib.scrypt(
                password.encode("utf-8"),
                salt=salt,
                n=n_val,
                r=r_val,
                p=p_val,
                maxmem=max(SCRYPT_MAXMEM, 128 * n_val * r_val * 2),
                dklen=32,
            )
        except Exception:
            return False, None
    else:
        master = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            int(norm["iterations"]),
            dklen=32,
        )

    computed_verifier, enc_key = _derive_keys(master)
    if hmac.compare_digest(computed_verifier, expected_verifier):
        return True, enc_key
    return False, None


def _canonical_security_payload(cfg_dict: dict) -> bytes:
    gen = (cfg_dict or {}).get("general") or {}
    auth = dict(gen.get("auth") or {})
    auth.pop("cfg_mac", None)
    cams_summary = []
    for c in (cfg_dict or {}).get("cameras") or []:
        if not isinstance(c, dict):
            continue
        uid = str(c.get("uuid") or "").strip()
        ms = str(c.get("main_source") or "").strip()
        ss = str(c.get("sub_source") or "").strip()
        cams_summary.append([
            uid,
            bool(ms),
            is_encrypted_source(ms) if ms else True,
            bool(ss),
            is_encrypted_source(ss) if ss else True,
        ])
    payload = {
        "auth": auth,
        "operation_mode": str(gen.get("operation_mode", "server") or "server").strip().lower(),
        "kiosk_mode": bool(gen.get("kiosk_mode", False)),
        "archive_root": str(gen.get("archive_root") or ""),
        "cameras": cams_summary,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_config_integrity_mac(cfg_dict: dict, enc_key: bytes) -> str:
    if not isinstance(enc_key, (bytes, bytearray)) or len(enc_key) != 32:
        raise ValueError("Encryption key must be 32 bytes")
    mac_key = _derive_cfg_mac_key(enc_key)
    digest = hmac.new(mac_key, _canonical_security_payload(cfg_dict), hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def verify_config_integrity_mac(cfg_dict: dict, enc_key: bytes) -> bool:
    auth = ((cfg_dict or {}).get("general") or {}).get("auth") or {}
    stored = str(auth.get("cfg_mac") or "").strip()
    if not stored:
        # Backward compatibility with configs saved before cfg_mac was introduced
        return True
    try:
        expected = compute_config_integrity_mac(cfg_dict, enc_key)
    except Exception:
        return False
    return hmac.compare_digest(stored, expected)


class AuthRateLimiter:
    """In-memory exponential backoff rate limiter against password brute-force."""

    def __init__(self, max_free_attempts: int = 5, base_delay: float = 1.0, max_delay: float = 30.0):
        self._lock = threading.Lock()
        self._max_free = max(1, int(max_free_attempts))
        self._base_delay = max(0.1, float(base_delay))
        self._max_delay = max(self._base_delay, float(max_delay))
        self._failures = 0
        self._locked_until = 0.0

    def check_allowed(self) -> tuple[bool, float]:
        with self._lock:
            now = time.monotonic()
            if now < self._locked_until:
                return False, max(0.0, self._locked_until - now)
            return True, 0.0

    def record_failure(self) -> float:
        with self._lock:
            self._failures += 1
            if self._failures >= self._max_free:
                exp = self._failures - self._max_free
                delay = min(self._max_delay, self._base_delay * (2 ** min(exp, 10)))
                self._locked_until = time.monotonic() + delay
                return delay
            return 0.0

    def record_success(self):
        with self._lock:
            self._failures = 0
            self._locked_until = 0.0


# ----------------------------------------------------------------------
# Нативний AES-256-GCM через Windows CNG (bcrypt.dll) без сторонніх залежностей
# ----------------------------------------------------------------------
_BCRYPT = None
_BCRYPT_LOCK = threading.Lock()
_BCRYPT_ALG_HANDLE = None
_BCRYPT_OBJ_LEN = 0

if sys.platform == "win32":
    try:
        class _BCRYPT_AUTH_INFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.ULONG),
                ("dwInfoVersion", wintypes.ULONG),
                ("pbNonce", ctypes.POINTER(ctypes.c_ubyte)),
                ("cbNonce", wintypes.ULONG),
                ("pbAuthData", ctypes.POINTER(ctypes.c_ubyte)),
                ("cbAuthData", wintypes.ULONG),
                ("pbTag", ctypes.POINTER(ctypes.c_ubyte)),
                ("cbTag", wintypes.ULONG),
                ("pbMacContext", ctypes.POINTER(ctypes.c_ubyte)),
                ("cbMacContext", wintypes.ULONG),
                ("cbAAD", wintypes.ULONG),
                ("cbData", ctypes.c_uint64),
                ("dwFlags", wintypes.ULONG),
            ]

        _dll = ctypes.windll.bcrypt
        _NTSTATUS = ctypes.c_long

        _dll.BCryptOpenAlgorithmProvider.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            wintypes.ULONG,
        ]
        _dll.BCryptOpenAlgorithmProvider.restype = _NTSTATUS

        _dll.BCryptCloseAlgorithmProvider.argtypes = [ctypes.c_void_p, wintypes.ULONG]
        _dll.BCryptCloseAlgorithmProvider.restype = _NTSTATUS

        _dll.BCryptSetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            wintypes.ULONG,
        ]
        _dll.BCryptSetProperty.restype = _NTSTATUS

        _dll.BCryptGetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.ULONG,
        ]
        _dll.BCryptGetProperty.restype = _NTSTATUS

        _dll.BCryptGenerateSymmetricKey.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
            wintypes.ULONG,
            wintypes.ULONG,
        ]
        _dll.BCryptGenerateSymmetricKey.restype = _NTSTATUS

        _dll.BCryptDestroyKey.argtypes = [ctypes.c_void_p]
        _dll.BCryptDestroyKey.restype = _NTSTATUS

        _dll.BCryptEncrypt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.ULONG,
        ]
        _dll.BCryptEncrypt.restype = _NTSTATUS

        _dll.BCryptDecrypt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.ULONG,
        ]
        _dll.BCryptDecrypt.restype = _NTSTATUS

        _BCRYPT = _dll
    except Exception:
        _BCRYPT = None


def _close_cached_bcrypt_alg():
    global _BCRYPT_ALG_HANDLE, _BCRYPT_OBJ_LEN
    with _BCRYPT_LOCK:
        alg = _BCRYPT_ALG_HANDLE
        _BCRYPT_ALG_HANDLE = None
        _BCRYPT_OBJ_LEN = 0
    if alg is not None and getattr(alg, "value", None) and _BCRYPT is not None:
        try:
            _BCRYPT.BCryptCloseAlgorithmProvider(alg, 0)
        except Exception:
            pass


atexit.register(_close_cached_bcrypt_alg)


def _get_cached_bcrypt_alg():
    global _BCRYPT_ALG_HANDLE, _BCRYPT_OBJ_LEN
    if _BCRYPT is None:
        raise RuntimeError("Windows CNG bcrypt.dll is unavailable")
    with _BCRYPT_LOCK:
        if _BCRYPT_ALG_HANDLE is not None and _BCRYPT_ALG_HANDLE.value:
            return _BCRYPT_ALG_HANDLE, _BCRYPT_OBJ_LEN

        alg = ctypes.c_void_p()
        st = _BCRYPT.BCryptOpenAlgorithmProvider(ctypes.byref(alg), "AES", None, 0)
        if st != 0:
            raise OSError(f"BCryptOpenAlgorithmProvider failed: 0x{st & 0xffffffff:08x}")
        try:
            mode = "ChainingModeGCM".encode("utf-16-le") + b"\x00\x00"
            mode_buf = ctypes.create_string_buffer(mode, len(mode))
            st = _BCRYPT.BCryptSetProperty(alg, "ChainingMode", mode_buf, len(mode), 0)
            if st != 0:
                raise OSError(f"BCryptSetProperty(ChainingMode) failed: 0x{st & 0xffffffff:08x}")

            obj_len = wintypes.ULONG(0)
            res_len = wintypes.ULONG(0)
            st = _BCRYPT.BCryptGetProperty(
                alg,
                "ObjectLength",
                ctypes.byref(obj_len),
                ctypes.sizeof(obj_len),
                ctypes.byref(res_len),
                0,
            )
            _BCRYPT_ALG_HANDLE = alg
            _BCRYPT_OBJ_LEN = int(obj_len.value) if (st == 0 and obj_len.value > 0) else 0
            return _BCRYPT_ALG_HANDLE, _BCRYPT_OBJ_LEN
        except Exception:
            if alg.value:
                _BCRYPT.BCryptCloseAlgorithmProvider(alg, 0)
            raise


def _bcrypt_aes_gcm_open_key(enc_key: bytes):
    if not isinstance(enc_key, (bytes, bytearray)) or len(enc_key) != 32:
        raise ValueError("AES-256-GCM key must be 32 bytes")
    alg, obj_len = _get_cached_bcrypt_alg()
    key = ctypes.c_void_p()
    key_obj = (ctypes.c_ubyte * obj_len)() if obj_len > 0 else None
    key_buf = (ctypes.c_ubyte * 32).from_buffer_copy(enc_key)
    st = _BCRYPT.BCryptGenerateSymmetricKey(
        alg,
        ctypes.byref(key),
        key_obj,
        obj_len if key_obj is not None else 0,
        key_buf,
        32,
        0,
    )
    if st != 0:
        raise OSError(f"BCryptGenerateSymmetricKey failed: 0x{st & 0xffffffff:08x}")
    return key, key_obj


def _aes_gcm_encrypt_bytes(plaintext: bytes, enc_key: bytes, aad: bytes = _AAD_V1) -> bytes:
    nonce = secrets.token_bytes(12)
    key, _key_obj = _bcrypt_aes_gcm_open_key(enc_key)
    try:
        nonce_buf = (ctypes.c_ubyte * 12).from_buffer_copy(nonce)
        aad_len = len(aad)
        aad_buf = (ctypes.c_ubyte * max(1, aad_len))()
        if aad_len > 0:
            ctypes.memmove(aad_buf, aad, aad_len)
        tag_buf = (ctypes.c_ubyte * 16)()

        info = _BCRYPT_AUTH_INFO()
        info.cbSize = ctypes.sizeof(_BCRYPT_AUTH_INFO)
        info.dwInfoVersion = 1
        info.pbNonce = nonce_buf
        info.cbNonce = 12
        info.pbAuthData = aad_buf if aad_len > 0 else None
        info.cbAuthData = aad_len
        info.pbTag = tag_buf
        info.cbTag = 16

        pt_len = len(plaintext)
        pt_buf = (ctypes.c_ubyte * max(1, pt_len))()
        if pt_len > 0:
            ctypes.memmove(pt_buf, plaintext, pt_len)
        ct_buf = (ctypes.c_ubyte * max(1, pt_len))()
        out_len = wintypes.ULONG(0)

        st = _BCRYPT.BCryptEncrypt(
            key,
            pt_buf if pt_len > 0 else None,
            pt_len,
            ctypes.byref(info),
            None,
            0,
            ct_buf if pt_len > 0 else None,
            pt_len,
            ctypes.byref(out_len),
            0,
        )
        if st != 0:
            raise OSError(f"BCryptEncrypt failed: 0x{st & 0xffffffff:08x}")
        return nonce + bytes(tag_buf) + bytes(ct_buf[: out_len.value])
    finally:
        if key.value:
            _BCRYPT.BCryptDestroyKey(key)


def _aes_gcm_decrypt_bytes(payload: bytes, enc_key: bytes, aad: bytes = _AAD_V1) -> bytes:
    if len(payload) < 28:
        raise ValueError("Encrypted payload too short")
    nonce = payload[:12]
    tag = payload[12:28]
    ct = payload[28:]

    key, _key_obj = _bcrypt_aes_gcm_open_key(enc_key)
    try:
        nonce_buf = (ctypes.c_ubyte * 12).from_buffer_copy(nonce)
        aad_len = len(aad)
        aad_buf = (ctypes.c_ubyte * max(1, aad_len))()
        if aad_len > 0:
            ctypes.memmove(aad_buf, aad, aad_len)
        tag_buf = (ctypes.c_ubyte * 16).from_buffer_copy(tag)

        info = _BCRYPT_AUTH_INFO()
        info.cbSize = ctypes.sizeof(_BCRYPT_AUTH_INFO)
        info.dwInfoVersion = 1
        info.pbNonce = nonce_buf
        info.cbNonce = 12
        info.pbAuthData = aad_buf if aad_len > 0 else None
        info.cbAuthData = aad_len
        info.pbTag = tag_buf
        info.cbTag = 16

        ct_len = len(ct)
        ct_buf = (ctypes.c_ubyte * max(1, ct_len))()
        if ct_len > 0:
            ctypes.memmove(ct_buf, ct, ct_len)
        pt_buf = (ctypes.c_ubyte * max(1, ct_len))()
        out_len = wintypes.ULONG(0)

        st = _BCRYPT.BCryptDecrypt(
            key,
            ct_buf if ct_len > 0 else None,
            ct_len,
            ctypes.byref(info),
            None,
            0,
            pt_buf if ct_len > 0 else None,
            ct_len,
            ctypes.byref(out_len),
            0,
        )
        if st != 0:
            raise ValueError("Failed to decrypt video source (invalid key or tampered data)")
        return bytes(pt_buf[: out_len.value])
    finally:
        if key.value:
            _BCRYPT.BCryptDestroyKey(key)


# ----------------------------------------------------------------------
# Кросплатформений fallback:
#   s2: HMAC-SHA256-CTR + HMAC-SHA256 EtM з контекстним AAD
#   s1: legacy декодер для старих токенів enc:s1:
# ----------------------------------------------------------------------
def _s1_keystream(cipher_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        blk = hashlib.sha256(cipher_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(blk)
        counter += 1
    return bytes(out[:length])


def _s1_decrypt_bytes(payload: bytes, enc_key: bytes) -> bytes:
    if len(payload) < 48:
        raise ValueError("Encrypted payload too short")
    nonce = payload[:16]
    tag = payload[16:48]
    ct = payload[48:]
    c_key = hmac.new(enc_key, b"s1-enc", hashlib.sha256).digest()
    m_key = hmac.new(enc_key, b"s1-mac", hashlib.sha256).digest()
    expected = hmac.new(m_key, _AAD_S1 + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Failed to decrypt video source (invalid key or tampered data)")
    ks = _s1_keystream(c_key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks))


def _s2_keystream(cipher_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        blk = hmac.new(cipher_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        out.extend(blk)
        counter += 1
    return bytes(out[:length])


def _s2_encrypt_bytes(plaintext: bytes, enc_key: bytes, aad: bytes) -> bytes:
    nonce = secrets.token_bytes(16)
    c_key = hmac.new(enc_key, b"s2-enc", hashlib.sha256).digest()
    m_key = hmac.new(enc_key, b"s2-mac", hashlib.sha256).digest()
    ks = _s2_keystream(c_key, nonce, len(plaintext))
    ct = bytes(a ^ b for a, b in zip(plaintext, ks))
    aad_len = len(aad).to_bytes(4, "big")
    tag = hmac.new(m_key, aad_len + aad + nonce + ct, hashlib.sha256).digest()
    return nonce + tag + ct


def _s2_decrypt_bytes(payload: bytes, enc_key: bytes, aad: bytes) -> bytes:
    if len(payload) < 48:
        raise ValueError("Encrypted payload too short")
    nonce = payload[:16]
    tag = payload[16:48]
    ct = payload[48:]
    c_key = hmac.new(enc_key, b"s2-enc", hashlib.sha256).digest()
    m_key = hmac.new(enc_key, b"s2-mac", hashlib.sha256).digest()
    aad_len = len(aad).to_bytes(4, "big")
    expected = hmac.new(m_key, aad_len + aad + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Failed to decrypt video source (invalid key or tampered data)")
    ks = _s2_keystream(c_key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks))


def encrypt_source(plaintext: str, enc_key: bytes, context: str = "") -> str:
    s = str(plaintext or "")
    if s == "":
        return ""
    if not isinstance(enc_key, (bytes, bytearray)) or len(enc_key) != 32:
        raise ValueError("Encryption key must be 32 bytes")
    raw = s.encode("utf-8")
    ctx_bytes = str(context or "").encode("utf-8")
    if _BCRYPT is not None:
        payload = _aes_gcm_encrypt_bytes(raw, enc_key, aad=_AAD_V2_PREFIX + ctx_bytes)
        return ENC_PREFIX_GCM_V2 + base64.b64encode(payload).decode("ascii")
    payload = _s2_encrypt_bytes(raw, enc_key, aad=_AAD_S2_PREFIX + ctx_bytes)
    return ENC_PREFIX_FALLBACK_V2 + base64.b64encode(payload).decode("ascii")


def decrypt_source(token: str, enc_key: bytes, context: str = "") -> str:
    s = str(token or "")
    if s == "":
        return ""
    ctx_bytes = str(context or "").encode("utf-8")
    if s.startswith(ENC_PREFIX_GCM_V2):
        b64_part = s[len(ENC_PREFIX_GCM_V2):]
        payload = base64.b64decode(b64_part.encode("ascii"), validate=True)
        return _aes_gcm_decrypt_bytes(payload, enc_key, aad=_AAD_V2_PREFIX + ctx_bytes).decode("utf-8")
    if s.startswith(ENC_PREFIX_GCM):
        b64_part = s[len(ENC_PREFIX_GCM):]
        payload = base64.b64decode(b64_part.encode("ascii"), validate=True)
        return _aes_gcm_decrypt_bytes(payload, enc_key, aad=_AAD_V1).decode("utf-8")
    if s.startswith(ENC_PREFIX_FALLBACK_V2):
        b64_part = s[len(ENC_PREFIX_FALLBACK_V2):]
        payload = base64.b64decode(b64_part.encode("ascii"), validate=True)
        return _s2_decrypt_bytes(payload, enc_key, aad=_AAD_S2_PREFIX + ctx_bytes).decode("utf-8")
    if s.startswith(ENC_PREFIX_FALLBACK):
        b64_part = s[len(ENC_PREFIX_FALLBACK):]
        payload = base64.b64decode(b64_part.encode("ascii"), validate=True)
        return _s1_decrypt_bytes(payload, enc_key).decode("utf-8")
    return s
