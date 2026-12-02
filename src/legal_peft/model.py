"""Base model + span-prediction head, wrapped with a LoRA or DoRA adapter.

Decoder-only LLMs (Llama, Qwen) have no built-in extractive-QA head, so a
small linear layer predicts a start and an end logit for every token. Only the
adapter weights and this head are trained.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModel, AutoTokenizer

from .config import Config
from .utils import resolve_dtype


class SpanQAModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        # Kept in float32 regardless of the backbone's dtype.
        self.qa_outputs = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, start_positions=None, end_positions=None):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = self.qa_outputs(hidden.to(self.qa_outputs.weight.dtype))
        start_logits, end_logits = logits.unbind(dim=-1)

        # Padding can never be part of an answer.
        pad = attention_mask == 0
        neg = torch.finfo(start_logits.dtype).min
        start_logits = start_logits.masked_fill(pad, neg)
        end_logits = end_logits.masked_fill(pad, neg)

        loss = None
        if start_positions is not None and end_positions is not None:
            ce = nn.CrossEntropyLoss()
            loss = (ce(start_logits, start_positions) + ce(end_logits, end_positions)) / 2
        return {"loss": loss, "start_logits": start_logits, "end_logits": end_logits}


def load_tokenizer(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required (offset mappings are used to locate answers).")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Answers are located by position, so pad on the right.
    tokenizer.padding_side = "right"
    return tokenizer


def _quantization_config(quant_bits: int, compute_dtype: torch.dtype):
    if quant_bits == 16:
        return None
    from transformers import BitsAndBytesConfig

    if quant_bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def build_model(cfg: Config, device: torch.device) -> SpanQAModel:
    if cfg.quant_bits != 16 and device.type != "cuda":
        raise RuntimeError(
            f"quant_bits={cfg.quant_bits} needs bitsandbytes on an NVIDIA (CUDA) GPU; "
            f"current device is {device.type}. Use quant_bits=16 for local development."
        )

    dtype = resolve_dtype(cfg.dtype, device)
    quant_config = _quantization_config(cfg.quant_bits, dtype)

    load_kwargs = dict(dtype=dtype)
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
    if device.type == "cuda":
        # Place the whole model on this GPU. If it does not fit, loading fails
        # loudly instead of silently offloading layers to the CPU.
        load_kwargs["device_map"] = {"": device.index or 0}

    backbone = AutoModel.from_pretrained(cfg.model_name, **load_kwargs)
    if device.type != "cuda":
        backbone.to(device)
    if hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False

    if quant_config is not None:
        backbone = prepare_model_for_kbit_training(
            backbone,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif cfg.gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        backbone.enable_input_require_grads()

    peft_config = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        use_dora=(cfg.method == "dora"),
        bias="none",
    )
    backbone = get_peft_model(backbone, peft_config)

    model = SpanQAModel(backbone, backbone.config.hidden_size)
    model.qa_outputs.to(device=device, dtype=torch.float32)
    return model


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable_params": trainable, "total_params": total,
            "trainable_pct": round(100 * trainable / total, 4) if total else 0.0}
