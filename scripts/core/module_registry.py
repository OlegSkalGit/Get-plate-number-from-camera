import os
import sys
import copy
import importlib
import importlib.util
import threading
import traceback
from datetime import datetime, date
from functools import lru_cache

from scripts.core.i18n import tr, get_language


def _tr_mod(mid: str, subkey: str, fallback: str, **kwargs) -> str:
    if not fallback and not kwargs:
        return tr(f"mod.{mid}.{subkey}", "")
    return tr(f"mod.{mid}.{subkey}", fallback, **kwargs)


@lru_cache(maxsize=512)
def _parse_date_cached(s: str):
    if not s or s.lower() in ("none", "unlimited", "null", "*"):
        return None
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def parse_date_str(val):
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val or "").strip()
    if not s:
        return None
    return _parse_date_cached(s)


def is_date_range_active(d_from_str: str, d_to_str: str) -> bool:
    df = parse_date_str(d_from_str)
    dt = parse_date_str(d_to_str)
    if df is None and dt is None:
        return True
    today = date.today()
    if df is not None and today < df:
        return False
    if dt is not None and today > dt:
        return False
    return True


def _file_sig(path: str):
    try:
        st = os.stat(path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except Exception:
        return None


class ModuleRegistry:
    """
    Реєстр незалежних підключуваних модулів (папка scripts/modules/).
    Автоматично знаходить нові модулі, підхоплює оновлення файлів модулів
    або бібліотек і не дозволяє збою одного модуля зламати програму.
    """
    def __init__(self, base_dir: str, extra_dirs=None, allow_hot_reload: bool = True):
        self.base_dir = os.path.abspath(base_dir)
        self._lock = threading.RLock()
        self._extra_dirs = [os.path.abspath(d) for d in (extra_dirs or [])]
        self._allow_hot_reload = bool(allow_hot_reload)

        self._modules = {}           # mod_id -> entry dict
        self._errors = {}            # mod_id_or_file -> error info dict
        self._file_sigs = {}         # path -> (mtime_ns, size)
        self._ignored_helpers = {}   # path -> (mtime_ns, size) for .py without MODULE_SPEC
        self._last_scan_ts = 0.0
        self._generation = 0
        self._kind_cache = {}
        self._cap_cache = {}
        self._help_cache_key = None
        self._help_cache_val = {}

        self.scan_and_load(force=False)

    def set_hot_reload_allowed(self, allowed: bool):
        with self._lock:
            self._allow_hot_reload = bool(allowed)

    def is_hot_reload_allowed(self) -> bool:
        with self._lock:
            return bool(self._allow_hot_reload)

    def get_search_dirs(self) -> list:
        dirs = []
        primary = os.path.join(self.base_dir, "scripts", "modules")
        dirs.append(primary)
        for ed in self._extra_dirs:
            if ed not in dirs:
                dirs.append(ed)
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            bundled = os.path.join(sys._MEIPASS, "scripts", "modules")
            if bundled not in dirs:
                dirs.append(bundled)
        return [d for d in dirs if os.path.isdir(d)]

    def _discover_module_files(self) -> dict:
        """Повертає {stem: file_path}; зовнішній scripts/modules має пріоритет над _MEIPASS."""
        found = {}
        for folder in self.get_search_dirs():
            try:
                names = sorted(os.listdir(folder))
            except Exception:
                continue
            for fname in names:
                if fname.startswith("_") or fname.startswith("."):
                    continue
                fpath = os.path.join(folder, fname)
                if os.path.isfile(fpath) and fname.lower().endswith(".py"):
                    stem = os.path.splitext(fname)[0]
                    if stem not in found:
                        found[stem] = fpath
                elif os.path.isdir(fpath):
                    init_py = os.path.join(fpath, "__init__.py")
                    if os.path.isfile(init_py) and fname not in found:
                        found[fname] = init_py
        return found

    def _load_one_file(self, stem: str, fpath: str, is_reload: bool = False):
        mod_full_name = f"scripts.modules.{stem}"
        prev_sys_mod = sys.modules.get(mod_full_name)
        try:
            importlib.invalidate_caches()
            spec = importlib.util.spec_from_file_location(mod_full_name, fpath)
            if spec is None or spec.loader is None:
                raise ImportError(tr("modreg.spec_error", "Failed to create import spec for {path}", path=fpath))
            py_mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_full_name] = py_mod
            # Читаємо й компілюємо напряму з вихідного файлу, щоб уникнути застарілого .pyc-кешу
            with open(fpath, "rb") as sf:
                src_bytes = sf.read()
            code_obj = compile(src_bytes, fpath, "exec")
            exec(code_obj, py_mod.__dict__)

            raw_spec = getattr(py_mod, "MODULE_SPEC", None)
            if not isinstance(raw_spec, dict) or not raw_spec.get("id"):
                # Відновлюємо sys.modules для допоміжного файлу, якщо не плагін
                if prev_sys_mod is not None:
                    sys.modules[mod_full_name] = prev_sys_mod
                else:
                    sys.modules.pop(mod_full_name, None)
                return None, None  # Звичайний допоміжний файл без MODULE_SPEC пропускаємо без помилки

            mod_id = str(raw_spec["id"]).strip()
            norm_spec = copy.deepcopy(raw_spec)
            norm_spec.setdefault("version", "1.0.0")
            norm_spec.setdefault("order", 100)
            norm_spec.setdefault("kind", "ai")
            norm_spec.setdefault("name", mod_id.capitalize())
            norm_spec.setdefault("icon", "🧩")
            norm_spec.setdefault("short_badge", mod_id[:2].upper())
            norm_spec.setdefault("description", "")
            norm_spec.setdefault("provides", [])
            norm_spec.setdefault("library_deps", [])
            norm_spec.setdefault("settings_schema", [])
            norm_spec.setdefault("notices", [])
            norm_spec.setdefault("archive", {"has_archive": False})

            entry = {
                "id": mod_id,
                "stem": stem,
                "file": fpath,
                "sig": _file_sig(fpath),
                "py_mod": py_mod,
                "spec": norm_spec,
                "reloaded": is_reload,
            }
            return entry, None
        except Exception as e:
            # Відкат sys.modules, щоб не залишати напівініціалізований модуль
            if prev_sys_mod is not None:
                sys.modules[mod_full_name] = prev_sys_mod
            else:
                sys.modules.pop(mod_full_name, None)
            err = {
                "id": stem,
                "file": fpath,
                "error": str(e),
                "traceback": traceback.format_exc(limit=4),
            }
            return None, err

    def scan_and_load(self, force: bool = False) -> dict:
        """
        Сканує папку модулів і підхоплює нові, оновлені або видалені модулі,
        а також оновлює динамічні можливості бібліотек у завантажених модулях.
        Повертає {'added': [...], 'updated': [...], 'removed': [...], 'errors': {...}, 'changed': bool}.
        """
        importlib.invalidate_caches()
        with self._lock:
            discovered = self._discover_module_files()
            prev_modules_snap = dict(self._modules)
            prev_ignored = dict(self._ignored_helpers)

        current_paths = set(discovered.values())
        to_load = []          # (stem, fpath, sig, prev_entry)
        kept_entries = {}     # mod_id -> prev_entry
        refresh_hooks = []    # [callable, ...]
        new_ignored = {}
        new_sigs = {}

        for stem, fpath in discovered.items():
            sig = _file_sig(fpath)
            new_sigs[fpath] = sig
            prev_entry = None
            for me in prev_modules_snap.values():
                if me["file"] == fpath:
                    prev_entry = me
                    break

            if prev_entry is not None and not force and prev_entry["sig"] == sig:
                kept_entries[prev_entry["id"]] = prev_entry
                rf = prev_entry["spec"].get("refresh_capabilities")
                if callable(rf):
                    refresh_hooks.append((prev_entry["id"], rf))
                continue

            if prev_entry is None and not force and prev_ignored.get(fpath) == sig:
                new_ignored[fpath] = sig
                continue

            to_load.append((stem, fpath, sig, prev_entry))

        # Завантаження/перезавантаження файлів та refresh_capabilities поза self._lock,
        # щоб уникнути взаємоблокувань із довільним кодом плагінів
        loaded_results = []
        for stem, fpath, sig, prev_entry in to_load:
            is_upd = prev_entry is not None
            entry, err = self._load_one_file(stem, fpath, is_reload=is_upd)
            loaded_results.append((stem, fpath, sig, prev_entry, is_upd, entry, err))

        for mid, rf in refresh_hooks:
            try:
                rf()
            except Exception as e:
                print(f"[ModuleRegistry] refresh_capabilities '{mid}': {e}")

        with self._lock:
            added = []
            updated = []
            removed = []

            for old_path in list(self._file_sigs.keys()):
                if old_path not in current_paths:
                    self._file_sigs.pop(old_path, None)
            for old_path in list(self._ignored_helpers.keys()):
                if old_path not in current_paths:
                    self._ignored_helpers.pop(old_path, None)

            for mid in list(self._modules.keys()):
                m_entry = self._modules[mid]
                if m_entry["file"] not in current_paths:
                    self._modules.pop(mid, None)
                    removed.append(mid)

            for ek in list(self._errors.keys()):
                if self._errors[ek].get("file") not in current_paths:
                    self._errors.pop(ek, None)

            new_modules = dict(kept_entries)
            for stem, fpath, sig, prev_entry, is_upd, entry, err in loaded_results:
                self._file_sigs[fpath] = sig
                if err is not None:
                    self._errors[stem] = err
                    # Зберігаємо попередній робочий модуль при збої гарячого перезавантаження
                    if prev_entry is not None and prev_entry["id"] not in new_modules:
                        new_modules[prev_entry["id"]] = prev_entry
                    print(f"[ModuleRegistry] Помилка завантаження модуля '{stem}' ({fpath}): {err['error']}")
                elif entry is None:
                    new_ignored[fpath] = sig
                    self._errors.pop(stem, None)
                    if prev_entry is not None and prev_entry["id"] not in removed:
                        removed.append(prev_entry["id"])
                else:
                    mod_id = entry["id"]
                    if mod_id in new_modules and new_modules[mod_id]["file"] != fpath:
                        dup_err = {
                            "id": stem,
                            "file": fpath,
                            "error": f"Duplicate module id '{mod_id}' (already loaded from {new_modules[mod_id]['file']})",
                            "traceback": "",
                        }
                        self._errors[stem] = dup_err
                        print(f"[ModuleRegistry] {dup_err['error']}")
                        continue
                    self._errors.pop(stem, None)
                    self._errors.pop(mod_id, None)
                    new_modules[mod_id] = entry
                    if is_upd:
                        updated.append(mod_id)
                    else:
                        added.append(mod_id)

            for fpath, sig in new_sigs.items():
                self._file_sigs[fpath] = sig
            self._ignored_helpers = new_ignored
            self._modules = new_modules
            self._kind_cache.clear()
            self._cap_cache.clear()
            self._help_cache_key = None
            changed = bool(added or updated or removed or force)
            if changed:
                self._generation += 1
            self._last_scan_ts = datetime.now().timestamp()

            return {
                "added": added,
                "updated": updated,
                "removed": removed,
                "errors": copy.deepcopy(self._errors),
                "changed": changed,
                "generation": self._generation,
            }

    def check_for_updates(self) -> dict:
        """Швидка перевірка на появу/зміну/видалення файлів у scripts/modules/."""
        with self._lock:
            if not self._allow_hot_reload:
                return {
                    "added": [],
                    "updated": [],
                    "removed": [],
                    "errors": copy.deepcopy(self._errors),
                    "changed": False,
                    "generation": self._generation,
                }
            discovered = self._discover_module_files()
            paths_now = set(discovered.values())
            paths_known = set(self._file_sigs.keys())
            need_scan = (paths_now != paths_known)
            if not need_scan:
                for _, fpath in discovered.items():
                    if _file_sig(fpath) != self._file_sigs.get(fpath):
                        need_scan = True
                        break
            if not need_scan:
                return {
                    "added": [],
                    "updated": [],
                    "removed": [],
                    "errors": copy.deepcopy(self._errors),
                    "changed": False,
                    "generation": self._generation,
                }
        return self.scan_and_load(force=False)

    def refresh_libraries_capabilities(self):
        """Повідомляє всі активні модулі перечитати стан зовнішніх бібліотек (FFmpeg, ORT, fast_alpr тощо)."""
        importlib.invalidate_caches()
        with self._lock:
            entries = list(self._modules.values())
        for ent in entries:
            rf = ent["spec"].get("refresh_capabilities")
            if callable(rf):
                try:
                    rf()
                except Exception as e:
                    print(f"[ModuleRegistry] refresh_capabilities '{ent['id']}': {e}")

    def list_modules(self, kind: str = None) -> list:
        with self._lock:
            cached = self._kind_cache.get(kind)
            if cached is None:
                vals = list(self._modules.values())
                if kind is not None:
                    vals = [v for v in vals if v["spec"].get("kind") == kind]
                vals.sort(key=lambda x: (int(x["spec"].get("order", 100)), str(x["id"])))
                cached = tuple(vals)
                self._kind_cache[kind] = cached
            return [dict(v) for v in cached]

    def get_module(self, mod_id: str):
        with self._lock:
            ent = self._modules.get(str(mod_id))
            return dict(ent) if ent is not None else None

    def get_spec(self, mod_id: str):
        with self._lock:
            ent = self._modules.get(str(mod_id))
            return dict(ent["spec"]) if ent is not None else None

    def get_errors(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._errors)

    def get_generation(self) -> int:
        with self._lock:
            return self._generation

    def list_by_capability(self, cap_name: str) -> list:
        with self._lock:
            cached = self._cap_cache.get(cap_name)
            if cached is None:
                vals = [v for v in self._modules.values() if cap_name in (v["spec"].get("provides") or [])]
                vals.sort(key=lambda x: (int(x["spec"].get("order", 100)), str(x["id"])))
                cached = tuple(vals)
                self._cap_cache[cap_name] = cached
            return [dict(v) for v in cached]

    def get_default_module_config(self, mod_id: str) -> dict:
        spec = self.get_spec(mod_id)
        if not spec:
            return {}
        cfg = {"on": bool(spec.get("default_enabled", True))}
        for fld in spec.get("settings_schema") or []:
            k = fld.get("key")
            if k:
                cfg[k] = copy.deepcopy(fld.get("default"))
            k_to = fld.get("key_to")
            if k_to:
                cfg[k_to] = copy.deepcopy(fld.get("default_to", ""))
        return cfg

    def build_all_default_camera_modules(self) -> dict:
        out = {}
        for ent in self.list_modules():
            out[ent["id"]] = self.get_default_module_config(ent["id"])
        return out

    def get_all_help_entries(self) -> dict:
        cur_lang = get_language()
        with self._lock:
            cache_key = (self._generation, cur_lang)
            if self._help_cache_key == cache_key:
                return dict(self._help_cache_val)
            mods = list(self._modules.values())

        help_map = {}
        for ent in mods:
            mid = ent["id"]
            mod_name = _tr_mod(mid, "name", ent["spec"].get("name", mid))
            raw_on_help = ent["spec"].get("on_help")
            if raw_on_help:
                on_desc = _tr_mod(mid, "on_help", raw_on_help)
            else:
                on_desc = tr(
                    "modreg.default_on_help",
                    "Enable or disable module '{name}' for this camera.",
                    name=mod_name,
                )
            help_map[f"{mid}.on"] = on_desc
            for fld in ent["spec"].get("settings_schema") or []:
                k = fld.get("key")
                if k and fld.get("help"):
                    help_map[f"{mid}.{k}"] = _tr_mod(mid, f"field.{k}.help", fld["help"])

        with self._lock:
            if self._generation == cache_key[0]:
                self._help_cache_key = cache_key
                self._help_cache_val = dict(help_map)
        return help_map

    def describe_modules_status(self) -> list:
        rows = []
        for ent in self.list_modules():
            mid = ent["id"]
            spec = ent["spec"]
            status_fn = spec.get("get_status_summary")
            ready_fn = spec.get("is_ready")
            lib_status = tr("mod.common.ready", "Ready")
            status_ok = True
            if callable(status_fn):
                try:
                    lib_status = str(status_fn(self.base_dir))
                except Exception as e:
                    lib_status = tr("modreg.check_error", "Check error: {err}", err=str(e))
                    status_ok = False
            if callable(ready_fn):
                try:
                    status_ok = bool(ready_fn(self.base_dir))
                except Exception:
                    status_ok = False
            rows.append({
                "id": mid,
                "name": _tr_mod(mid, "name", spec.get("name", mid)),
                "icon": spec.get("icon", "🧩"),
                "version": spec.get("version", "1.0.0"),
                "kind": spec.get("kind", "ai"),
                "file": ent["file"],
                "status": lib_status,
                "status_ok": status_ok,
                "error": "",
            })
        for ek, eobj in self.get_errors().items():
            rows.append({
                "id": ek,
                "name": ek,
                "icon": "⚠",
                "version": "—",
                "kind": "error",
                "file": eobj.get("file", ""),
                "status": tr("modreg.load_error", "Load error: {err}", err=str(eobj.get("error", ""))),
                "status_ok": False,
                "error": eobj.get("traceback", ""),
            })
        return rows

    def collect_library_dependencies(self) -> list:
        """Збирає унікальний перелік Python-залежностей з усіх завантажених плагінів."""
        out = []
        seen = set()
        for ent in self.list_modules():
            for dep in (ent["spec"].get("library_deps") or []):
                s = str(dep or "").strip()
                low = s.lower()
                if s and low not in seen:
                    seen.add(low)
                    out.append(s)
        return out

    def check_modules_resources(self) -> list:
        """Швидко перевіряє стан ресурсів/моделей усіх завантажених модулів без завантаження."""
        results = []
        for ent in self.list_modules():
            mid = ent["id"]
            spec = ent["spec"]
            fn = spec.get("ensure_resources")
            if callable(fn):
                try:
                    res = fn(self.base_dir, download=False, progress_cb=None) or {}
                except Exception as e:
                    res = {
                        "ok": False,
                        "downloaded": [],
                        "missing": [],
                        "message": tr("modreg.check_error", "Check error: {err}", err=str(e)),
                    }
            else:
                st_fn = spec.get("get_status_summary")
                msg = tr("mod.common.ready", "Ready")
                is_ok = True
                if callable(st_fn):
                    try:
                        msg = str(st_fn(self.base_dir))
                    except Exception as e:
                        msg = tr("modreg.check_error", "Check error: {err}", err=str(e))
                        is_ok = False
                res = {"ok": is_ok, "downloaded": [], "missing": [], "message": msg}
            results.append({
                "id": mid,
                "name": _tr_mod(mid, "name", spec.get("name", mid)),
                "icon": spec.get("icon", "🧩"),
                "ok": bool(res.get("ok", True)),
                "downloaded": list(res.get("downloaded") or []),
                "missing": list(res.get("missing") or []),
                "message": str(res.get("message") or ""),
            })
        return results

    def ensure_modules_resources(self, progress_cb=None) -> list:
        """Перевіряє та за потреби довантажує ресурси/моделі модулів через хук MODULE_SPEC['ensure_resources']."""
        results = []
        for ent in self.list_modules():
            mid = ent["id"]
            spec = ent["spec"]
            mod_name = _tr_mod(mid, "name", spec.get("name", mid))
            fn = spec.get("ensure_resources")
            if callable(fn):
                try:
                    def _mod_prog(msg, _name=mod_name):
                        if progress_cb:
                            progress_cb(f"[{_name}] {msg}")

                    res = fn(self.base_dir, download=True, progress_cb=_mod_prog) or {}
                except Exception as e:
                    res = {
                        "ok": False,
                        "downloaded": [],
                        "missing": [],
                        "message": tr("modreg.error_msg", "Error: {err}", err=str(e)),
                    }
            else:
                res = {"ok": True, "downloaded": [], "missing": [], "message": tr("mod.common.ready", "Ready")}
            results.append({
                "id": mid,
                "name": mod_name,
                "icon": spec.get("icon", "🧩"),
                "ok": bool(res.get("ok", True)),
                "downloaded": list(res.get("downloaded") or []),
                "missing": list(res.get("missing") or []),
                "message": str(res.get("message") or ""),
            })
        self.refresh_libraries_capabilities()
        return results

    def recommend_camera_modules(
        self,
        caps: dict,
        cam_cfg: dict = None,
        cur_modules: dict = None,
        active_cam_count: int = 1,
    ) -> dict:
        """Збирає оптимальні параметри модулів (для камери або шаблону) через хук 'recommend_settings'."""
        updates_by_mod = {}
        notes = []
        cur_mods = cur_modules if isinstance(cur_modules, dict) else ((cam_cfg or {}).get("modules") or {})
        for ent in self.list_modules():
            mid = ent["id"]
            spec = ent["spec"]
            rec_fn = spec.get("recommend_settings")
            if not callable(rec_fn):
                continue
            try:
                res = rec_fn(
                    caps,
                    cam_cfg=cam_cfg,
                    cur_mod_cfg=cur_mods.get(mid) if isinstance(cur_mods.get(mid), dict) else {},
                    active_cam_count=active_cam_count,
                )
            except Exception as e:
                print(f"[ModuleRegistry] recommend_settings '{mid}': {e}")
                continue
            if not isinstance(res, dict):
                continue
            upd = res.get("updates")
            if isinstance(upd, dict) and upd:
                updates_by_mod[mid] = copy.deepcopy(upd)
            mod_notes = res.get("notes") or []
            if mod_notes:
                notes.append({
                    "id": mid,
                    "name": _tr_mod(mid, "name", spec.get("name", mid)),
                    "icon": spec.get("icon", "🧩"),
                    "notes": [str(n) for n in mod_notes if str(n).strip()],
                })
        return {"updates_by_mod": updates_by_mod, "notes": notes}
