import os
import json
import sqlite3
import threading
import time


class ArchiveIndex:
    """
    Легковаговий SQLite (WAL) індекс архівних подій (номери, обличчя, кадри),
    який кешує сканування директорій за їхнім mtime_ns і прибирає повторні os.walk().
    Повністю зворотно-сумісний із існуючою файловою структурою архіву.
    """

    def __init__(self, archive_root: str, read_only: bool = False):
        self.archive_root = os.path.abspath(archive_root)
        self.db_path = os.path.join(self.archive_root, ".archive_index.sqlite3")
        self.read_only = bool(read_only)
        self._lock = threading.RLock()
        self._conn = None
        self._init_db()

    def _init_db(self):
        with self._lock:
            if self.read_only and not os.path.isfile(self.db_path):
                return
            try:
                if not self.read_only:
                    os.makedirs(self.archive_root, exist_ok=True)
                uri = f"file:{self.db_path}?mode=ro" if self.read_only else self.db_path
                conn = sqlite3.connect(
                    uri,
                    uri=self.read_only,
                    timeout=5.0,
                    check_same_thread=False,
                )
                if not self.read_only:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS dir_cache (
                            kind TEXT NOT NULL,
                            dir_path TEXT NOT NULL,
                            mtime_ns INTEGER NOT NULL,
                            updated_at REAL NOT NULL,
                            payload_json TEXT NOT NULL,
                            PRIMARY KEY (kind, dir_path)
                        )
                        """
                    )
                    conn.commit()
                self._conn = conn
            except Exception:
                self._conn = None

    def close(self):
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    @staticmethod
    def _dir_mtime_ns(dir_path: str) -> int:
        try:
            st = os.stat(dir_path)
            return int(st.st_mtime_ns)
        except Exception:
            return -1

    def get_cached_dir(self, kind: str, dir_path: str):
        """Повертає збережений список записів для папки, якщо її mtime_ns не змінився, інакше None."""
        norm_dir = os.path.abspath(dir_path)
        cur_mtime = self._dir_mtime_ns(norm_dir)
        if cur_mtime < 0:
            return None
        with self._lock:
            if self._conn is None:
                return None
            try:
                row = self._conn.execute(
                    "SELECT mtime_ns, payload_json FROM dir_cache WHERE kind=? AND dir_path=?",
                    (str(kind), norm_dir),
                ).fetchone()
                if row and int(row[0]) == cur_mtime:
                    return json.loads(row[1])
            except Exception:
                return None
        return None

    def put_cached_dir(self, kind: str, dir_path: str, records: list):
        if self.read_only:
            return
        norm_dir = os.path.abspath(dir_path)
        cur_mtime = self._dir_mtime_ns(norm_dir)
        if cur_mtime < 0:
            return
        try:
            payload = json.dumps(records, ensure_ascii=False)
        except Exception:
            return
        with self._lock:
            if self._conn is None:
                self._init_db()
            if self._conn is None:
                return
            try:
                self._conn.execute(
                    """
                    INSERT INTO dir_cache (kind, dir_path, mtime_ns, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(kind, dir_path) DO UPDATE SET
                        mtime_ns=excluded.mtime_ns,
                        updated_at=excluded.updated_at,
                        payload_json=excluded.payload_json
                    """,
                    (str(kind), norm_dir, cur_mtime, time.time(), payload),
                )
                self._conn.commit()
            except Exception:
                pass

    def invalidate_dir(self, kind: str, dir_path: str = None):
        if self.read_only:
            return
        with self._lock:
            if self._conn is None:
                return
            try:
                if dir_path is None:
                    self._conn.execute("DELETE FROM dir_cache WHERE kind=?", (str(kind),))
                else:
                    self._conn.execute(
                        "DELETE FROM dir_cache WHERE kind=? AND dir_path=?",
                        (str(kind), os.path.abspath(dir_path)),
                    )
                self._conn.commit()
            except Exception:
                pass


_INDEX_POOL_LOCK = threading.Lock()
_INDEX_POOL = {}


def get_archive_index(archive_root: str, read_only: bool = False) -> ArchiveIndex:
    key = (os.path.normcase(os.path.abspath(archive_root)), bool(read_only))
    with _INDEX_POOL_LOCK:
        idx = _INDEX_POOL.get(key)
        if idx is None:
            idx = ArchiveIndex(archive_root, read_only=read_only)
            _INDEX_POOL[key] = idx
        return idx
