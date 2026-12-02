"""Run configuration.

Every experiment is described by one `Config`. Values come from (in order of
precedence): command-line `--set key=value` overrides, a YAML file, then the
defaults below.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

VALID_METHODS = ("lora", "dora")
VALID_QUANT_BITS = (16, 8, 4)


@dataclass
class Config:
    # --- Adapter / method ---------------------------------------------------
    # "lora" or "dora". QLoRA is LoRA on a quantized base model, so it is
    # expressed as method="lora" with quant_bits=4 (not a separate method).
    method: str = "lora"
    rank: int = 8
    lora_alpha: Optional[int] = None  # None -> 2 * rank
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])

    # --- Base model precision ----------------------------------------------
    # 16 = no quantization; 8 / 4 = bitsandbytes quantization (CUDA only).
    quant_bits: int = 16
    # Compute dtype for the base model: "auto", "float32", "float16", "bfloat16".
    # auto -> bf16 on GPUs that support it, fp16 on older CUDA GPUs (e.g. T4),
    #         float32 on Apple MPS and CPU.
    dtype: str = "auto"

    # --- Model / data -------------------------------------------------------
    model_name: str = "Qwen/Qwen2.5-0.5B"
    dataset_name: str = "theatticusproject/cuad-qa"
    # The cuad-qa loading script is not supported by datasets>=4, so load the
    # auto-converted parquet branch instead.
    dataset_revision: Optional[str] = "refs/convert/parquet"
    max_length: int = 512
    doc_stride: int = 128

    # Number of QA examples (question/contract pairs) to use. None = all.
    train_subset: Optional[int] = None
    eval_subset: Optional[int] = None

    # Negative downsampling for TRAINING chunks only. Most chunks of a long
    # contract contain no answer; keep every answer-bearing chunk plus
    # `neg_ratio` no-answer chunks per answer-bearing chunk. None = keep all.
    neg_ratio: Optional[float] = 1.0

    # --- Training -----------------------------------------------------------
    epochs: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    batch_size: int = 4
    grad_accum_steps: int = 1
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    seed: int = 42

    # --- Runtime / output ---------------------------------------------------
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    output_dir: str = "results"
    run_tag: str = ""  # optional free-text suffix for the run name
    log_every: int = 10
    save_adapter: bool = False
    num_workers: int = 0

    # ------------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.method = self.method.lower()
        if self.method == "qlora":
            warnings.warn(
                "method='qlora' is LoRA on a 4-bit base model; using method='lora', quant_bits=4."
            )
            self.method = "lora"
            self.quant_bits = 4
        if self.method not in VALID_METHODS:
            raise ValueError(f"method must be one of {VALID_METHODS}, got {self.method!r}")
        if self.quant_bits not in VALID_QUANT_BITS:
            raise ValueError(f"quant_bits must be one of {VALID_QUANT_BITS}, got {self.quant_bits}")
        if self.lora_alpha is None:
            self.lora_alpha = 2 * self.rank

    @property
    def run_name(self) -> str:
        model_short = self.model_name.rstrip("/").split("/")[-1]
        name = f"{model_short}_{self.method}_r{self.rank}_q{self.quant_bits}_seed{self.seed}"
        return f"{name}_{self.run_tag}" if self.run_tag else name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(value: str, current: Any) -> Any:
    """Turn a command-line string into the type of the existing field value."""
    if value.lower() in ("none", "null"):
        return None
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "y")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        return [v.strip() for v in value.split(",") if v.strip()]
    # current is None or str: let YAML parse numbers/bools sensibly
    return yaml.safe_load(value)


def load_config(path: Optional[str] = None, overrides: Optional[list[str]] = None) -> Config:
    values: dict[str, Any] = {}
    if path:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})

    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")

    defaults = Config()
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in known:
            raise ValueError(f"Unknown config key in override: {key!r}")
        current = values.get(key, getattr(defaults, key))
        values[key] = _coerce(raw.strip(), current)

    return Config(**values)
