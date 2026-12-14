"""Adaptive duty-cycle pacing and macOS Darwin thread QoS control for quiet inference."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

MIN_CAPACITY = 20
MAX_CAPACITY = 100
CAPACITY_STEP = 10
DEFAULT_CAPACITY = 100
VALID_CAPACITIES: tuple[int, ...] = tuple(range(MIN_CAPACITY, MAX_CAPACITY + 1, CAPACITY_STEP))
MAX_SINGLE_PAUSE_S = 15.0

# macOS Darwin <sys/qos.h> constants (pthread_set_qos_class_self_np).
_QOS_CLASS_USER_INITIATED = 0x19
_QOS_CLASS_UTILITY = 0x11

_TLS = threading.local()
_PTHREAD_SET_QOS: Any = None
_PTHREAD_QOS_CHECKED = False


def _load_pthread_set_qos() -> Any:
    global _PTHREAD_SET_QOS, _PTHREAD_QOS_CHECKED
    if _PTHREAD_QOS_CHECKED:
        return _PTHREAD_SET_QOS
    _PTHREAD_QOS_CHECKED = True
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fn = lib.pthread_set_qos_class_self_np
        fn.argtypes = [ctypes.c_uint, ctypes.c_int]
        fn.restype = ctypes.c_int
        _PTHREAD_SET_QOS = fn
    except Exception:
        _PTHREAD_SET_QOS = None
    return _PTHREAD_SET_QOS


def set_thread_qos(low_priority: bool) -> bool:
    """Switch the current thread between macOS Utility (E-core friendly) and User-Initiated QoS."""
    fn = _load_pthread_set_qos()
    if fn is None:
        return False
    qos = _QOS_CLASS_UTILITY if low_priority else _QOS_CLASS_USER_INITIATED
    try:
        return int(fn(qos, 0)) == 0
    except Exception:
        return False


def normalize_capacity(value: Any) -> int:
    """Strictly validate a capacity percentage in 20..100 (10% steps)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"capacity must be an integer between {MIN_CAPACITY} and {MAX_CAPACITY} in {CAPACITY_STEP}% steps"
        )
    if value < MIN_CAPACITY or value > MAX_CAPACITY or value % CAPACITY_STEP != 0:
        raise ValueError(
            f"capacity must be an integer between {MIN_CAPACITY} and {MAX_CAPACITY} in {CAPACITY_STEP}% steps"
        )
    return value


def snap_capacity(value: Any, default: int = DEFAULT_CAPACITY) -> int:
    """Defensively clamp and snap a configured capacity value to the nearest valid 10% step."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN
        return default
    clamped = max(float(MIN_CAPACITY), min(float(MAX_CAPACITY), num))
    snapped = int(round(clamped / CAPACITY_STEP)) * CAPACITY_STEP
    return max(MIN_CAPACITY, min(MAX_CAPACITY, snapped))


class InferenceCancelled(Exception):
    """Raised when an active request's cancellation callback fires mid-prefill."""


def current_capacity_controller() -> CapacityController | None:
    """Return the active `CapacityController` bound to the current worker thread, if any."""
    return getattr(_TLS, "controller", None)


def current_cancel_check() -> Callable[[], bool] | None:
    """Return the active request cancellation predicate bound to the current worker thread."""
    return getattr(_TLS, "cancel_check", None)


@contextmanager
def cancel_scope(cancel_check: Callable[[], bool] | None) -> Iterator[None]:
    """Bind a request cancellation predicate without altering capacity pacing."""
    prev_cancel = getattr(_TLS, "cancel_check", None)
    _TLS.cancel_check = cancel_check
    try:
        yield
    finally:
        _TLS.cancel_check = prev_cancel


class CapacityController:
    """Thread-safe duty-cycle pacer with instant wakeup on live capacity updates."""

    def __init__(
        self,
        initial: int = DEFAULT_CAPACITY,
        *,
        max_pause_s: float = MAX_SINGLE_PAUSE_S,
        poll_s: float = 0.25,
    ) -> None:
        self._cond = threading.Condition()
        self._capacity: int = normalize_capacity(initial)
        self._generation: int = 0
        self._max_pause_s: float = max(0.0, float(max_pause_s))
        self._poll_s: float = max(0.01, float(poll_s))

    @property
    def capacity(self) -> int:
        return self._capacity

    def set_capacity(self, value: int) -> int:
        """Update target capacity (20..100 in 10% steps) and wake any sleeping worker immediately."""
        cap = normalize_capacity(value)
        with self._cond:
            if cap != self._capacity:
                self._capacity = cap
                self._generation += 1
                self._cond.notify_all()
        return cap

    def apply_qos(self) -> None:
        """Apply Darwin QoS for the current capacity only when the priority class changes."""
        want_low = self._capacity < MAX_CAPACITY
        cur_low = getattr(_TLS, "qos_low", None)
        if cur_low is want_low:
            return
        set_thread_qos(want_low)
        _TLS.qos_low = want_low

    @contextmanager
    def scope(self, *, cancel_check: Callable[[], bool] | None = None) -> Iterator[CapacityController]:
        """Bind this controller to the current inference thread for the duration of a request."""
        prev_ctrl = getattr(_TLS, "controller", None)
        prev_cancel = getattr(_TLS, "cancel_check", None)
        _TLS.controller = self
        _TLS.cancel_check = cancel_check
        self.apply_qos()
        try:
            yield self
        finally:
            _TLS.controller = prev_ctrl
            _TLS.cancel_check = prev_cancel
            if prev_ctrl is not None:
                prev_ctrl.apply_qos()
            elif getattr(_TLS, "qos_low", False):
                set_thread_qos(False)
                _TLS.qos_low = False

    def pace(
        self,
        active_s: float,
        *,
        sync_fn: Callable[[], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> float:
        """Sleep proportionally to `active_s` to hold the configured duty cycle; wakes on live updates."""
        cap = self._capacity
        self.apply_qos()
        if cap >= MAX_CAPACITY or active_s <= 0.0:
            return 0.0
        if sync_fn is not None:
            sync_fn()
        start = time.monotonic()
        synced_check = cancel_check if cancel_check is not None else getattr(_TLS, "cancel_check", None)
        while True:
            with self._cond:
                cap = self._capacity
                gen = self._generation
            self.apply_qos()
            if cap >= MAX_CAPACITY:
                break
            target = min(self._max_pause_s, active_s * (100 - cap) / cap)
            slept = time.monotonic() - start
            remaining = target - slept
            if remaining <= 0.0005:
                break
            if synced_check is not None and synced_check():
                break
            wait_s = min(remaining, self._poll_s)
            with self._cond:
                if self._generation == gen:
                    self._cond.wait(timeout=wait_s)
        return time.monotonic() - start


__all__ = [
    "CAPACITY_STEP",
    "CapacityController",
    "DEFAULT_CAPACITY",
    "InferenceCancelled",
    "MAX_CAPACITY",
    "MAX_SINGLE_PAUSE_S",
    "MIN_CAPACITY",
    "VALID_CAPACITIES",
    "cancel_scope",
    "current_cancel_check",
    "current_capacity_controller",
    "normalize_capacity",
    "set_thread_qos",
    "snap_capacity",
]
