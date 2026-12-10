import sys
import time
import atexit
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, wait


_IO_LOCK = threading.Lock()
_IO_EXECUTOR = None
_PENDING_FUTURES = set()
_SHUTTING_DOWN = False

MAX_QUEUED_IO = 256
_QUEUE_SLOTS = threading.BoundedSemaphore(MAX_QUEUED_IO)
_LAST_DROP_WARN_TS = 0.0


def _get_executor_locked() -> ThreadPoolExecutor:
    global _IO_EXECUTOR
    if _IO_EXECUTOR is None:
        _IO_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nvr_io")
    return _IO_EXECUTOR


def submit_io(fn, *args, critical: bool = False, **kwargs):
    """
    Ставить дискову операцію у спільний обмежений пул I/O-потоків із захистом від
    переповнення черги (backpressure) та логуванням помилок.
    """
    global _LAST_DROP_WARN_TS

    if critical:
        acquired = _QUEUE_SLOTS.acquire(blocking=True, timeout=1.0)
    else:
        acquired = _QUEUE_SLOTS.acquire(blocking=False)
    if not acquired:
        if critical:
            # Для критичних записів (БД, конфіги) виконуємо синхронно, якщо пул перевантажений
            try:
                fn(*args, **kwargs)
            except Exception as e:
                print(f"[io_pool] Critical synchronous fallback failed: {e}", file=sys.stderr)
            return None
        now = time.monotonic()
        if (now - _LAST_DROP_WARN_TS) >= 5.0:
            _LAST_DROP_WARN_TS = now
            print("[io_pool] I/O queue full; dropping non-critical write to prevent memory growth", file=sys.stderr)
        return None

    def _run_guarded():
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                _QUEUE_SLOTS.release()
            except ValueError:
                pass

    def _on_done(f):
        with _IO_LOCK:
            _PENDING_FUTURES.discard(f)
        try:
            exc = f.exception()
        except Exception:
            exc = None
        if exc is not None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=3)).strip()
            print(f"[io_pool] Background I/O task error: {tb}", file=sys.stderr)

    run_sync = False
    fut = None
    with _IO_LOCK:
        if _SHUTTING_DOWN:
            run_sync = True
        else:
            ex = _get_executor_locked()
            try:
                fut = ex.submit(_run_guarded)
                _PENDING_FUTURES.add(fut)
            except RuntimeError:
                run_sync = True

    if run_sync:
        try:
            _run_guarded()
        except Exception as e:
            print(f"[io_pool] Fallback I/O task error: {e}", file=sys.stderr)
        return None

    try:
        fut.add_done_callback(_on_done)
    except Exception:
        with _IO_LOCK:
            _PENDING_FUTURES.discard(fut)
    return fut


def flush_io(timeout: float = 5.0):
    """Очікує завершення всіх запланованих дискових операцій перед виходом."""
    deadline = time.monotonic() + max(0.1, float(timeout))
    while True:
        with _IO_LOCK:
            futs = list(_PENDING_FUTURES)
        if not futs:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            done, not_done = wait(futs, timeout=remaining)
            if not not_done:
                # Re-check once in case a task scheduled a follow-up before exiting
                with _IO_LOCK:
                    if not _PENDING_FUTURES:
                        return
            else:
                return
        except Exception:
            return


def shutdown_io(wait_pending: bool = True, timeout: float = 5.0):
    global _IO_EXECUTOR, _SHUTTING_DOWN
    with _IO_LOCK:
        _SHUTTING_DOWN = True
    if wait_pending:
        flush_io(timeout=timeout)
    with _IO_LOCK:
        ex = _IO_EXECUTOR
        _IO_EXECUTOR = None
        _PENDING_FUTURES.clear()
        _SHUTTING_DOWN = False
    if ex is not None:
        try:
            ex.shutdown(wait=bool(wait_pending), cancel_futures=not bool(wait_pending))
        except TypeError:
            try:
                ex.shutdown(wait=bool(wait_pending))
            except Exception:
                pass
        except Exception:
            pass


atexit.register(shutdown_io, True, 2.5)
