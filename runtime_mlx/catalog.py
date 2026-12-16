"""Hardware-aware Qwen4-35B-A3B model catalog and macOS storage inspection."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SWIFT_OVERLAY_DISK_GB = 2.56
SWIFT_OVERLAY_REVISION = "b4be5d497ee6c2ac6312aa32f88fdfead364422e"
SWIFT_OVERLAY_REVISION_PREFIX = SWIFT_OVERLAY_REVISION[:12]


@dataclass(frozen=True)
class Qwen4Variant:
    """One published Qwen4-35B-A3B LookAtMyQuant checkpoint edition."""

    repo_id: str
    full_table_repo_id: str
    short_name: str
    display_name: str
    peak_memory_gb: float
    compact_disk_gb: float
    full_table_disk_gb: float
    is_split: bool
    default_router_mode: str | None
    summary: str
    swift_peak_memory_gb: float | None = None

    @property
    def supports_swift(self) -> bool:
        return not self.is_split

    def effective_memory_gb(self, *, swift: bool = False) -> float:
        if swift and self.swift_peak_memory_gb is not None:
            return self.swift_peak_memory_gb
        return self.peak_memory_gb

    def effective_disk_gb(self, *, full_table: bool = False, swift: bool = False) -> float:
        base = self.full_table_disk_gb if full_table else self.compact_disk_gb
        return round(base + (SWIFT_OVERLAY_DISK_GB if (swift and self.supports_swift) else 0.0), 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


QWEN4_CATALOG: tuple[Qwen4Variant, ...] = (
    Qwen4Variant(
        repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
        full_table_repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable",
        short_name="18.6 GB",
        display_name="Qwen4-35B-A3B (18.6 GB Edition)",
        peak_memory_gb=18.57,
        compact_disk_gb=26.49,
        full_table_disk_gb=60.57,
        is_split=False,
        default_router_mode=None,
        summary="Highest quality whole checkpoint. Best for Macs with 32 GB or more unified memory.",
        swift_peak_memory_gb=19.85,
    ),
    Qwen4Variant(
        repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        full_table_repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-FullTable",
        short_name="14.0 GB",
        display_name="Qwen4-35B-A3B (14.0 GB Edition)",
        peak_memory_gb=14.02,
        compact_disk_gb=21.94,
        full_table_disk_gb=56.03,
        is_split=False,
        default_router_mode=None,
        summary="Balanced quality and speed. Fits 24 GB Macs with full 256K context and zero swap.",
        swift_peak_memory_gb=15.50,
    ),
    Qwen4Variant(
        repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
        full_table_repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB-FullTable",
        short_name="11.8 GB",
        display_name="Qwen4-35B-A3B (11.8 GB Edition)",
        peak_memory_gb=11.85,
        compact_disk_gb=19.77,
        full_table_disk_gb=53.86,
        is_split=False,
        default_router_mode=None,
        summary="Compact whole checkpoint. Leaves extra memory headroom on 24 GB Macs.",
        swift_peak_memory_gb=13.38,
    ),
    Qwen4Variant(
        repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB",
        full_table_repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-51.6GB-FullTable",
        short_name="5.3 GB Split",
        display_name="Qwen4-35B-A3B (5.3 GB Split)",
        peak_memory_gb=5.30,
        compact_disk_gb=22.09,
        full_table_disk_gb=56.18,
        is_split=True,
        default_router_mode="balanced",
        summary="Disk-streaming split keeping 1,956 hot experts in RAM. Fits 16 GB Macs.",
    ),
    Qwen4Variant(
        repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
        full_table_repo_id="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-51.2GB-FullTable",
        short_name="3.5 GB Split",
        display_name="Qwen4-35B-A3B (3.5 GB Split)",
        peak_memory_gb=3.50,
        compact_disk_gb=19.93,
        full_table_disk_gb=54.01,
        is_split=True,
        default_router_mode="balanced",
        summary="Lowest memory disk-streaming split (3.5 GB RAM). Runs on 8 GB to 16 GB Macs.",
    ),
)

_BY_REPO = {v.repo_id: v for v in QWEN4_CATALOG}
_BY_FULL_REPO = {v.full_table_repo_id: v for v in QWEN4_CATALOG}


@dataclass(frozen=True)
class HardwareProfile:
    chip: str
    total_ram_bytes: int
    total_ram_gb: float
    recommended_working_set_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sysctl_str(key: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=2.0).strip()
        return out or None
    except Exception:
        return None


def detect_hardware(*, use_mlx: bool = False) -> HardwareProfile:
    """Detect Apple Silicon chip name and unified memory size without heavy imports."""
    mem_bytes = 0
    chip = None
    working_set = None

    if use_mlx:
        try:
            import mlx.core as mx

            info = mx.device_info() or {}
            mem_bytes = int(info.get("memory_size", 0) or 0)
            chip = str(info.get("device_name") or "") or None
            ws = info.get("max_recommended_working_set_size")
            if isinstance(ws, int) and ws > 0:
                working_set = ws
        except Exception:
            pass

    if mem_bytes <= 0:
        raw = _sysctl_str("hw.memsize")
        if raw and raw.isdigit():
            mem_bytes = int(raw)
        else:
            try:
                mem_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except (AttributeError, OSError, ValueError):
                mem_bytes = 16 * (1024**3)

    if not chip:
        chip = _sysctl_str("machdep.cpu.brand_string") or platform.processor() or platform.machine()

    ram_gb = round(mem_bytes / (1024**3), 1)
    return HardwareProfile(
        chip=chip,
        total_ram_bytes=mem_bytes,
        total_ram_gb=ram_gb,
        recommended_working_set_bytes=working_set,
    )


def fit_rating(variant: Qwen4Variant, ram_gb: float, *, swift: bool = False) -> str:
    """Rate how comfortably `variant` fits in `ram_gb` GiB of unified memory."""
    if swift:
        if variant.is_split:
            return "too_large"
        if ram_gb >= 32.0:
            return "ideal" if variant.repo_id.endswith(("-18.6GB", "-14.0GB")) else "fits"
        if ram_gb >= 22.0:
            if variant.repo_id.endswith("-11.8GB"):
                return "ideal"
            if variant.repo_id.endswith("-14.0GB"):
                return "fits"
            return "too_large"
        return "too_large"
    if ram_gb >= 32.0:
        return "ideal" if variant.repo_id.endswith(("-18.6GB", "-14.0GB")) else "fits"
    if ram_gb >= 22.0:
        if variant.repo_id.endswith("-14.0GB"):
            return "ideal"
        if variant.repo_id.endswith("-18.6GB"):
            return "tight"
        return "fits"
    if ram_gb >= 15.0:
        if variant.repo_id.endswith("-3.5-17.1GB"):
            return "ideal"
        if variant.repo_id.endswith("-5.3-17.5GB"):
            return "fits"
        if variant.repo_id.endswith("-11.8GB"):
            return "tight"
        return "too_large"
    # 8-12 GB Macs
    if variant.repo_id.endswith("-3.5-17.1GB"):
        return "ideal"
    if variant.repo_id.endswith("-5.3-17.5GB"):
        return "tight"
    return "too_large"


def recommend_qwen4(ram_gb: float | None = None, *, swift: bool = False) -> tuple[Qwen4Variant, str | None]:
    """Return `(recommended_variant, router_mode)` for a Mac's unified memory size."""
    if ram_gb is None:
        ram_gb = detect_hardware().total_ram_gb
    if swift:
        if ram_gb >= 32.0:
            return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB"], None
        return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"], None
    if ram_gb >= 32.0:
        return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB"], None
    if ram_gb >= 22.0:
        return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"], None
    if ram_gb >= 15.0:
        return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB"], "balanced"
    return _BY_REPO["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB"], "fast"


def lookup_variant(repo_id: str) -> Qwen4Variant | None:
    return _BY_REPO.get(repo_id) or _BY_FULL_REPO.get(repo_id)


def resolve_variant_shorthand(spec: str) -> Qwen4Variant | None:
    """Resolve a friendly checkpoint shorthand (`18.6gb`, `14gb`, `11.8gb`, `5.3gb`, `3.5gb`) or repo ID."""
    direct = lookup_variant(spec)
    if direct is not None:
        return direct
    key = spec.strip().lower().replace(" ", "").replace("_", "-")
    if not key:
        return None
    aliases: dict[str, str] = {
        "18.6": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
        "18.6gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
        "14": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        "14.0": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        "14gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        "14.0gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        "11.8": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
        "11.8gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
        "5.3": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB",
        "5.3gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB",
        "5.3-17.5gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB",
        "3.5": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
        "3.5gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
        "3.5-17.1gb": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
    }
    repo = aliases.get(key)
    return _BY_REPO.get(repo) if repo else None


def hf_home_dir(hf_home: str | Path | None = None) -> Path:
    """Resolve the Hugging Face root directory without mutating environment state."""
    if hf_home:
        base = Path(hf_home).expanduser()
        return base.parent if base.name == "hub" else base
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser()
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        p = Path(env_hub).expanduser()
        return p.parent if p.name == "hub" else p
    return Path.home() / ".cache" / "huggingface"


def hf_hub_dir(hf_home: str | Path | None = None) -> Path:
    """Resolve the Hugging Face `hub` cache directory without mutating environment state."""
    if hf_home:
        base = Path(hf_home).expanduser()
        return base if base.name == "hub" else base / "hub"
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub).expanduser()
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def swift_overlays_dir(hf_home: str | Path | None = None) -> Path:
    """Return the SSD-safe directory for auto-built Swift overlays inside `hf_home`."""
    return hf_home_dir(hf_home) / "lamq6-overlays"


def _repo_cache_dir_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _find_local_swift_overlay(overlays_root: Path, repo_id: str) -> tuple[Path | None, int]:
    """Find a completed Swift overlay directory for `repo_id` inside `overlays_root`."""
    if not overlays_root.is_dir():
        return None, 0
    prefix = f"swift-{repo_id.replace('/', '--')}-"
    suffix = f"-{SWIFT_OVERLAY_REVISION_PREFIX}"
    candidates = [
        p for p in overlays_root.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and p.name.endswith(suffix) and (p / "manifest.json").is_file()
    ]
    if not candidates:
        return None, 0
    best = max(candidates, key=lambda p: p.stat().st_mtime)
    size_bytes = 0
    for fp in best.iterdir():
        if fp.is_file() and not fp.is_symlink():
            try:
                size_bytes += fp.stat().st_size
            except OSError:
                pass
    return best, size_bytes


def scan_local_models(hf_home: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Inspect local Hugging Face cache for downloaded Qwen4 catalog editions."""
    hub = hf_hub_dir(hf_home)
    overlays_root = swift_overlays_dir(hf_home)
    results: dict[str, dict[str, Any]] = {}
    for variant in QWEN4_CATALOG:
        for rid in (variant.repo_id, variant.full_table_repo_id):
            repo_dir = hub / _repo_cache_dir_name(rid)
            snaps_dir = repo_dir / "snapshots"
            snapshot_path: Path | None = None
            if snaps_dir.is_dir():
                for child in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if child.is_dir() and (child / "manifest.json").exists():
                        snapshot_path = child
                        break
            size_bytes = 0
            blobs_dir = repo_dir / "blobs"
            if blobs_dir.is_dir():
                for bf in blobs_dir.iterdir():
                    if bf.is_file() and not bf.name.endswith(".incomplete"):
                        try:
                            size_bytes += bf.stat().st_size
                        except OSError:
                            pass
            swift_path: Path | None = None
            swift_bytes = 0
            if variant.supports_swift:
                swift_path, swift_bytes = _find_local_swift_overlay(overlays_root, rid)
            results[rid] = {
                "downloaded": snapshot_path is not None,
                "size_bytes": size_bytes,
                "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
                "swift_overlay_ready": swift_path is not None,
                "swift_overlay_bytes": swift_bytes,
                "swift_overlay_path": str(swift_path) if swift_path is not None else None,
            }
    return results


def list_external_volumes(volumes_root: Path = Path("/Volumes")) -> list[dict[str, Any]]:
    """List mounted external volumes under `/Volumes/` with available space."""
    out: list[dict[str, Any]] = []
    if not volumes_root.is_dir():
        return out
    for entry in sorted(volumes_root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_symlink() and entry.resolve() == Path("/"):
                continue
            if not entry.is_dir():
                continue
            usage = shutil.disk_usage(entry)
        except OSError:
            continue
        out.append({
            "name": entry.name,
            "path": str(entry),
            "free_bytes": int(usage.free),
            "total_bytes": int(usage.total),
        })
    return out
