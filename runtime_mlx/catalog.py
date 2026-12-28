"""Hardware-aware Qwen4-35B-A3B, Mistral 5 Nano, and Muse Glimmer 1.5 catalog and macOS storage inspection."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .model_config import ModelDefaults, SamplingDefaults, model_defaults_for_family


SWIFT_OVERLAY_DISK_GB = 2.56
SWIFT_OVERLAY_REVISION = "b4be5d497ee6c2ac6312aa32f88fdfead364422e"
SWIFT_OVERLAY_REVISION_PREFIX = SWIFT_OVERLAY_REVISION[:12]

MISTRAL5_MANIFEST_FORMATS: frozenset[str] = frozenset({
    "mistral5-nano-lamq-v1",
    "mistral5-nano-lamq-mixed-v1",
})
MISTRAL5_PRESETS: tuple[str, ...] = ("all", "32gb_5090", "24gb", "24gb_mac", "16gb", "12gb")
MISTRAL5_AUTO_PRESETS: tuple[str, ...] = ("auto", *MISTRAL5_PRESETS)

GLIMMER_BUNDLE_FORMAT = "glimmer-lamq-1"
GLIMMER_HF_FORMAT = "muse_glimmer"
GLIMMER_MANIFEST_FILE = "lamq_glimmer_manifest.json"
GLIMMER_MANIFEST_FORMATS: frozenset[str] = frozenset({
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_HF_FORMAT,
})
GLIMMER_DEFAULT_DRAFTER = "netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"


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
    def family(self) -> str:
        return "qwen4"

    @property
    def defaults(self) -> ModelDefaults:
        return model_defaults_for_family(self.family)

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
class Mistral5Variant:
    """One published Mistral 5 Nano (NemoChonk-Nano-95B-A7B) LookAtMyQuant checkpoint edition."""

    repo_id: str
    short_name: str
    display_name: str
    resident_memory_gb: float
    disk_gb: float
    streaming_24gb_memory_gb: float
    streaming_16gb_memory_gb: float
    streaming_12gb_memory_gb: float
    summary: str
    family: str = "mistral5"

    @property
    def peak_memory_gb(self) -> float:
        return self.resident_memory_gb

    @property
    def defaults(self) -> ModelDefaults:
        return model_defaults_for_family(self.family)

    @property
    def is_split(self) -> bool:
        return False

    @property
    def supports_swift(self) -> bool:
        return False

    @property
    def full_table_repo_id(self) -> str:
        return self.repo_id

    @property
    def default_router_mode(self) -> str | None:
        return None

    def effective_memory_gb(self, *, preset: str | None = None, ram_gb: float | None = None) -> float:
        """Return estimated peak unified memory in GB for a residency preset or Mac RAM size."""
        chosen = preset
        if chosen in (None, "", "auto"):
            if ram_gb is not None:
                chosen = recommend_mistral5_preset(self, ram_gb)
            else:
                return self.resident_memory_gb
        if chosen == "all":
            return self.resident_memory_gb
        if chosen == "24gb_mac":
            return self.streaming_24gb_memory_gb
        if chosen == "16gb":
            return self.streaming_16gb_memory_gb
        if chosen == "12gb":
            return self.streaming_12gb_memory_gb
        if chosen == "24gb":
            return min(self.resident_memory_gb, 20.5)
        if chosen == "32gb_5090":
            return min(self.resident_memory_gb, 26.5)
        return self.resident_memory_gb

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MISTRAL5_CATALOG: tuple[Mistral5Variant, ...] = (
    Mistral5Variant(
        repo_id="shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        short_name="Nano 38 GB",
        display_name="Mistral 5 Nano (38 GB Edition)",
        resident_memory_gb=38.4,
        disk_gb=40.0,
        streaming_24gb_memory_gb=10.8,
        streaming_16gb_memory_gb=13.3,
        streaming_12gb_memory_gb=10.3,
        summary="Highest quality 95B-A7B checkpoint. Runs resident on 48 GB+ Macs or streams at 10.8 GB on 24 GB Macs.",
    ),
    Mistral5Variant(
        repo_id="shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        short_name="Nano 32 GB",
        display_name="Mistral 5 Nano (32 GB Edition)",
        resident_memory_gb=32.5,
        disk_gb=34.1,
        streaming_24gb_memory_gb=10.8,
        streaming_16gb_memory_gb=13.3,
        streaming_12gb_memory_gb=10.3,
        summary="Balanced 95B-A7B checkpoint. Runs resident on 48 GB+ Macs or streams at 10.8 GB on 24 GB Macs.",
    ),
    Mistral5Variant(
        repo_id="shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        short_name="Nano 24 GB",
        display_name="Mistral 5 Nano (24 GB Edition)",
        resident_memory_gb=24.0,
        disk_gb=25.7,
        streaming_24gb_memory_gb=10.8,
        streaming_16gb_memory_gb=13.3,
        streaming_12gb_memory_gb=10.3,
        summary="Compact 95B-A7B checkpoint. Resident on 32 GB+ Macs; streams at 10.8 GB on 24 GB Macs and 13.3 GB on 16 GB Macs.",
    ),
)

_MISTRAL5_BY_REPO = {v.repo_id: v for v in MISTRAL5_CATALOG}
_MISTRAL5_BY_LEAF = {v.repo_id.rsplit("/", 1)[-1]: v for v in MISTRAL5_CATALOG}


@dataclass(frozen=True)
class GlimmerVariant:
    """One curated Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`) checkpoint edition."""

    repo_id: str
    short_name: str
    display_name: str
    peak_memory_gb: float
    disk_gb: float
    default_global_kv: str
    default_drafter: str
    quant_recipe: str
    summary: str
    text_only_default: bool = True
    family: str = "glimmer"

    @property
    def defaults(self) -> ModelDefaults:
        return model_defaults_for_family(self.family)

    @property
    def is_split(self) -> bool:
        return False

    @property
    def supports_swift(self) -> bool:
        return False

    @property
    def full_table_repo_id(self) -> str:
        return self.repo_id

    @property
    def default_router_mode(self) -> str | None:
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


GLIMMER_CATALOG: tuple[GlimmerVariant, ...] = (
    GlimmerVariant(
        repo_id="netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        short_name="Glimmer TCQ 4-bit",
        display_name="Muse Glimmer 1.5 (LayerFit TCQ 4-bit)",
        peak_memory_gb=13.5,
        disk_gb=16.15,
        default_global_kv="q4_0",
        default_drafter="netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        quant_recipe="stq-4bit",
        summary="MIT STQ trellis 4-bit build. Text-only repack fits 24 GB Macs with DFlash-2.",
    ),
    GlimmerVariant(
        repo_id="netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit",
        short_name="Glimmer TCQ 3-bit",
        display_name="Muse Glimmer 1.5 (LayerFit TCQ 3-bit)",
        peak_memory_gb=10.2,
        disk_gb=12.68,
        default_global_kv="q8_0",
        default_drafter="netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        quant_recipe="stq-3bit",
        summary="Compact MIT STQ trellis 3-bit build. Leaves wide KV headroom on 24 GB Macs.",
    ),
    GlimmerVariant(
        repo_id="precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw",
        short_name="Glimmer Mixed 4.67bpw",
        display_name="Muse Glimmer 1.5 (Mixed 4.67 bpw)",
        peak_memory_gb=15.3,
        disk_gb=17.39,
        default_global_kv="q4_0",
        default_drafter="precisit/Muse-Glimmer-1.5-30B-assistant-MLX-4bit",
        quant_recipe="affine-mixed-4.67bpw",
        summary="Calibrated mixed-precision affine build. Repacks text-only with DFlash-2 for 24 GB Macs.",
    ),
    GlimmerVariant(
        repo_id="smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit",
        short_name="Glimmer QAD INT4",
        display_name="Muse Glimmer 1.5 (Text QAD INT4)",
        peak_memory_gb=15.7,
        disk_gb=15.67,
        default_global_kv="q4_0",
        default_drafter="seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit",
        quant_recipe="affine-qad-4bit",
        summary="Text-only lossless Meta QAD INT4 repack with FP16 norms and QAT DFlash-2 pairing.",
    ),
)

_GLIMMER_BY_REPO = {v.repo_id: v for v in GLIMMER_CATALOG}
_GLIMMER_BY_LEAF = {v.repo_id.rsplit("/", 1)[-1]: v for v in GLIMMER_CATALOG}


@dataclass(frozen=True)
class MlxLmVariant:
    """One curated compact `mlx-lm` checkpoint edition for fast everyday assistant chat."""

    repo_id: str
    short_name: str
    display_name: str
    peak_memory_gb: float
    disk_gb: float
    family: str
    summary: str
    supports_vision: bool = False

    @property
    def defaults(self) -> ModelDefaults:
        return model_defaults_for_family(self.family)

    @property
    def is_split(self) -> bool:
        return False

    @property
    def supports_swift(self) -> bool:
        return False

    @property
    def full_table_repo_id(self) -> str:
        return self.repo_id

    @property
    def default_router_mode(self) -> str | None:
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SMALL_MLX_CATALOG: tuple[MlxLmVariant, ...] = (
    MlxLmVariant(
        repo_id="FermionResearch/Neutrino-2",
        short_name="Neutrino-2",
        display_name="Neutrino-2 (4.8 GB)",
        peak_memory_gb=6.3,
        disk_gb=4.64,
        family="neutrino2",
        summary="26.4B looped reasoning model in 4.8 GB with Fermion-KV (131K context) and speculative draft head.",
        supports_vision=False,
    ),
    MlxLmVariant(
        repo_id="LiquidAI/LFM3-1.7B-MLX-8bit",
        short_name="LFM3 1.7B",
        display_name="LFM3 1.7B (8-bit MLX)",
        peak_memory_gb=2.2,
        disk_gb=1.86,
        family="lfm3",
        summary="Compact 1.7B tri-hybrid assistant in 8-bit MLX. Fast everyday replies and tool use in ~2 GB RAM.",
        supports_vision=False,
    ),
)

_MLX_LM_BY_REPO = {v.repo_id: v for v in SMALL_MLX_CATALOG}
_MLX_LM_BY_LEAF = {v.repo_id.rsplit("/", 1)[-1]: v for v in SMALL_MLX_CATALOG}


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


def lookup_mistral5_variant(repo_id: str) -> Mistral5Variant | None:
    """Look up a published Mistral 5 Nano edition by HF repo ID or directory basename."""
    cleaned = repo_id.strip().rstrip("/")
    if not cleaned:
        return None
    direct = _MISTRAL5_BY_REPO.get(cleaned)
    if direct is not None:
        return direct
    leaf = cleaned.rsplit("/", 1)[-1]
    return _MISTRAL5_BY_LEAF.get(leaf)


def lookup_glimmer_variant(repo_id: str) -> GlimmerVariant | None:
    """Look up a curated Muse Glimmer 1.5 edition by HF repo ID or directory basename."""
    cleaned = repo_id.strip().rstrip("/")
    if not cleaned:
        return None
    direct = _GLIMMER_BY_REPO.get(cleaned)
    if direct is not None:
        return direct
    leaf = cleaned.rsplit("/", 1)[-1]
    return _GLIMMER_BY_LEAF.get(leaf)


def is_glimmer_model(model_ref: str) -> bool:
    """Return True if `model_ref` refers to a Muse Glimmer 1.5 bundle or HF checkpoint."""
    cleaned = str(model_ref or "").strip()
    if not cleaned:
        return False
    if lookup_glimmer_variant(cleaned) is not None:
        return True
    p = Path(cleaned).expanduser()
    if (cleaned.startswith(("/", "~", ".")) or p.is_dir()) and p.is_dir():
        for fname in (GLIMMER_MANIFEST_FILE, "manifest.json"):
            mpath = p / fname
            if mpath.is_file():
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and str(data.get("format", "")).startswith("glimmer-lamq"):
                        return True
                except (OSError, ValueError, TypeError):
                    pass
        cfg_path = p / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    mtype = str(cfg.get("model_type") or "").strip().lower()
                    tcfg = cfg.get("text_config")
                    tmtype = str(tcfg.get("model_type") or "").strip().lower() if isinstance(tcfg, dict) else ""
                    if mtype == GLIMMER_HF_FORMAT or tmtype == GLIMMER_HF_FORMAT:
                        return True
            except (OSError, ValueError, TypeError):
                pass
    lowered = cleaned.lower()
    return any(token in lowered for token in ("muse-glimmer", "muse_glimmer", "glimmer-1.5", "glimmer-lamq"))


def recommend_glimmer_kv_mode(ram_gb: float | None = None) -> str:
    """Return the hardware-aware global KV cache mode (`q4_0` <= 28 GiB, `q8_0` > 28 GiB)."""
    if ram_gb is None:
        ram_gb = detect_hardware().total_ram_gb
    return "q8_0" if ram_gb > 28.0 else "q4_0"


def glimmer_fit_rating(variant: GlimmerVariant, ram_gb: float) -> str:
    """Rate how comfortably a Muse Glimmer 1.5 `variant` fits in `ram_gb` GiB of unified memory."""
    if ram_gb >= 32.0:
        return "ideal" if variant.quant_recipe != "stq-3bit" else "fits"
    if ram_gb >= 22.0:
        if variant.quant_recipe in ("stq-4bit", "stq-3bit"):
            return "ideal"
        return "fits"
    if ram_gb >= 15.0:
        return "tight" if variant.quant_recipe == "stq-3bit" else "too_large"
    return "too_large"


def recommend_glimmer(ram_gb: float | None = None) -> tuple[GlimmerVariant, str]:
    """Return `(recommended_variant, default_global_kv)` for Muse Glimmer 1.5 on a Mac's unified memory."""
    if ram_gb is None:
        ram_gb = detect_hardware().total_ram_gb
    kv_mode = recommend_glimmer_kv_mode(ram_gb)
    if ram_gb >= 22.0:
        variant = _GLIMMER_BY_REPO["netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit"]
    else:
        variant = _GLIMMER_BY_REPO["netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit"]
    return variant, kv_mode


def lookup_mlx_lm_variant(repo_id: str) -> MlxLmVariant | None:
    """Look up a curated compact `mlx-lm` edition by HF repo ID or directory basename."""
    cleaned = repo_id.strip().rstrip("/")
    if not cleaned:
        return None
    direct = _MLX_LM_BY_REPO.get(cleaned)
    if direct is not None:
        return direct
    leaf = cleaned.rsplit("/", 1)[-1]
    return _MLX_LM_BY_LEAF.get(leaf)


def mlx_lm_fit_rating(variant: MlxLmVariant, ram_gb: float) -> str:
    """Rate how comfortably a compact MLX `variant` fits in `ram_gb` GiB of unified memory."""
    margin = ram_gb - variant.peak_memory_gb
    if margin >= 6.0:
        return "ideal"
    if margin >= 2.5:
        return "fits"
    if margin >= 0.8:
        return "tight"
    return "too_large"


def is_mistral5_model(model_ref: str) -> bool:
    """Return True if `model_ref` refers to a Mistral 5 Nano (NemoChonk) checkpoint."""
    cleaned = str(model_ref or "").strip()
    if not cleaned:
        return False
    if lookup_mistral5_variant(cleaned) is not None:
        return True
    if cleaned.startswith(("/", "~", ".")) or Path(cleaned).expanduser().is_dir():
        manifest_path = Path(cleaned).expanduser() / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("format"), str):
                    return data["format"] in MISTRAL5_MANIFEST_FORMATS
            except (OSError, ValueError, TypeError):
                pass
    lowered = cleaned.lower()
    return any(token in lowered for token in ("mistral-5-nano", "mistral5-nano", "nemochonk"))


def recommend_mistral5_preset(variant: Mistral5Variant, ram_gb: float) -> str:
    """Return the hardware-aware Mistral 5 Nano residency preset for `variant` on `ram_gb` GiB RAM."""
    if ram_gb >= variant.resident_memory_gb + 8.0:
        return "all"
    if ram_gb >= 22.0:
        return "24gb_mac"
    if ram_gb >= 15.0:
        return "16gb"
    return "12gb"


def mistral5_fit_rating(variant: Mistral5Variant, ram_gb: float) -> str:
    """Rate how comfortably a Mistral 5 Nano `variant` fits in `ram_gb` GiB of unified memory."""
    if ram_gb >= 46.5:
        return "ideal" if variant.repo_id.endswith(("-38GB", "-32GB")) else "fits"
    if ram_gb >= 40.5:
        return "ideal" if variant.repo_id.endswith(("-32GB", "-24GB")) else "fits"
    if ram_gb >= 22.0:
        return "ideal" if variant.repo_id.endswith("-24GB") else "fits"
    if ram_gb >= 15.0:
        return "ideal" if variant.repo_id.endswith("-24GB") else "tight"
    if ram_gb >= 11.0:
        return "tight" if variant.repo_id.endswith("-24GB") else "too_large"
    return "too_large"


def recommend_mistral5(ram_gb: float | None = None) -> tuple[Mistral5Variant, str]:
    """Return `(recommended_variant, preset)` for Mistral 5 Nano on a Mac's unified memory size."""
    if ram_gb is None:
        ram_gb = detect_hardware().total_ram_gb
    if ram_gb >= 46.5:
        variant = _MISTRAL5_BY_REPO["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB"]
    elif ram_gb >= 40.5:
        variant = _MISTRAL5_BY_REPO["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB"]
    else:
        variant = _MISTRAL5_BY_REPO["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"]
    return variant, recommend_mistral5_preset(variant, ram_gb)


def resolve_variant_shorthand(spec: str) -> Qwen4Variant | Mistral5Variant | GlimmerVariant | MlxLmVariant | None:
    """Resolve a friendly checkpoint shorthand (`18.6gb`, `14gb`, `nano-24gb`, `glimmer`, `lfm3`, etc.) or repo ID."""
    direct = lookup_variant(spec)
    if direct is not None:
        return direct
    direct_m5 = lookup_mistral5_variant(spec)
    if direct_m5 is not None:
        return direct_m5
    direct_gl = lookup_glimmer_variant(spec)
    if direct_gl is not None:
        return direct_gl
    direct_mlx = lookup_mlx_lm_variant(spec)
    if direct_mlx is not None:
        return direct_mlx
    key = spec.strip().lower().replace(" ", "").replace("_", "-")
    if not key:
        return None
    qwen4_aliases: dict[str, str] = {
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
    qwen4_repo = qwen4_aliases.get(key)
    if qwen4_repo:
        return _BY_REPO.get(qwen4_repo)
    mistral5_aliases: dict[str, str] = {
        "nano-38": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "nano-38gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "nano38": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "nano38gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "mistral5-38": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "mistral5-38gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "mistral-5-nano-38gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "m5-38gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        "nano-32": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "nano-32gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "nano32": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "nano32gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "mistral5-32": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "mistral5-32gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "mistral-5-nano-32gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "m5-32gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        "nano": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "nano-24": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "nano-24gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "nano24": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "nano24gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "mistral5": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "mistral5-24": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "mistral5-24gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "mistral-5-nano-24gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        "m5-24gb": "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
    }
    mistral5_repo = mistral5_aliases.get(key)
    if mistral5_repo:
        return _MISTRAL5_BY_REPO.get(mistral5_repo)
    glimmer_aliases: dict[str, str] = {
        "glimmer": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "glimmer-1.5": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "glimmer1.5": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "muse-glimmer": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "muse-glimmer-1.5": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "glimmer-4bit": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "glimmer-tcq-4bit": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        "glimmer-3bit": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit",
        "glimmer-tcq-3bit": "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit",
        "glimmer-mixed": "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw",
        "glimmer-4.67bpw": "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw",
        "glimmer-qad": "smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit",
        "glimmer-int4": "smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit",
    }
    glimmer_repo = glimmer_aliases.get(key)
    if glimmer_repo:
        return _GLIMMER_BY_REPO.get(glimmer_repo)
    mlx_aliases: dict[str, str] = {
        "lfm3": "LiquidAI/LFM3-1.7B-MLX-8bit",
        "lfm3-1.7b": "LiquidAI/LFM3-1.7B-MLX-8bit",
        "lfm3-8bit": "LiquidAI/LFM3-1.7B-MLX-8bit",
        "lfm3-1.7b-8bit": "LiquidAI/LFM3-1.7B-MLX-8bit",
        "neutrino2": "FermionResearch/Neutrino-2",
        "neutrino-2": "FermionResearch/Neutrino-2",
    }
    mlx_repo = mlx_aliases.get(key)
    return _MLX_LM_BY_REPO.get(mlx_repo) if mlx_repo else None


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


def _scan_repo_cache(hub: Path, repo_id: str) -> tuple[Path | None, int]:
    """Return `(latest_snapshot_path, total_blob_bytes)` for a cached HF repo."""
    repo_dir = hub / _repo_cache_dir_name(repo_id)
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
    return snapshot_path, size_bytes


def _scan_mlx_repo_cache(hub: Path, repo_id: str) -> tuple[Path | None, int]:
    """Return `(latest_snapshot_path, total_blob_bytes)` for a cached compact HF repo."""
    repo_dir = hub / _repo_cache_dir_name(repo_id)
    snaps_dir = repo_dir / "snapshots"
    snapshot_path: Path | None = None
    if snaps_dir.is_dir():
        for child in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not child.is_dir():
                continue
            if (child / "neutrino-2-mac.weights").is_file():
                snapshot_path = child
                break
            if (
                (child / "config.json").is_file()
                and (
                    (child / "model.safetensors").exists()
                    or (child / "model.safetensors.index.json").exists()
                    or any(child.glob("*.safetensors"))
                )
            ):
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
    return snapshot_path, size_bytes


def _scan_glimmer_repo_cache(hub: Path, repo_id: str) -> tuple[Path | None, int]:
    """Return `(latest_snapshot_path, total_blob_bytes)` for a cached Muse Glimmer 1.5 repo."""
    repo_dir = hub / _repo_cache_dir_name(repo_id)
    snaps_dir = repo_dir / "snapshots"
    snapshot_path: Path | None = None
    if snaps_dir.is_dir():
        for child in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not child.is_dir():
                continue
            if (child / GLIMMER_MANIFEST_FILE).is_file() or (child / "manifest.json").is_file():
                snapshot_path = child
                break
            if (
                (child / "config.json").is_file()
                and (
                    (child / "model.safetensors").exists()
                    or (child / "model.safetensors.index.json").exists()
                    or any(child.glob("*.safetensors"))
                )
            ):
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
    return snapshot_path, size_bytes


def scan_local_models(hf_home: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Inspect local Hugging Face cache for downloaded Qwen4, Mistral 5 Nano, Muse Glimmer 1.5, and compact MLX editions."""
    hub = hf_hub_dir(hf_home)
    overlays_root = swift_overlays_dir(hf_home)
    results: dict[str, dict[str, Any]] = {}
    for variant in QWEN4_CATALOG:
        for rid in (variant.repo_id, variant.full_table_repo_id):
            snapshot_path, size_bytes = _scan_repo_cache(hub, rid)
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
    for variant in MISTRAL5_CATALOG:
        rid = variant.repo_id
        snapshot_path, size_bytes = _scan_repo_cache(hub, rid)
        results[rid] = {
            "downloaded": snapshot_path is not None,
            "size_bytes": size_bytes,
            "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
            "swift_overlay_ready": False,
            "swift_overlay_bytes": 0,
            "swift_overlay_path": None,
        }
    for variant in GLIMMER_CATALOG:
        rid = variant.repo_id
        snapshot_path, size_bytes = _scan_glimmer_repo_cache(hub, rid)
        results[rid] = {
            "downloaded": snapshot_path is not None,
            "size_bytes": size_bytes,
            "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
            "swift_overlay_ready": False,
            "swift_overlay_bytes": 0,
            "swift_overlay_path": None,
        }
    for variant in SMALL_MLX_CATALOG:
        rid = variant.repo_id
        snapshot_path, size_bytes = _scan_mlx_repo_cache(hub, rid)
        results[rid] = {
            "downloaded": snapshot_path is not None,
            "size_bytes": size_bytes,
            "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
            "swift_overlay_ready": False,
            "swift_overlay_bytes": 0,
            "swift_overlay_path": None,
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
