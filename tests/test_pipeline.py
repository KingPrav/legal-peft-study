"""End-to-end smoke test that runs offline on CPU in under a minute.

Builds a tiny randomly initialised Llama model and a word-level tokenizer,
writes a synthetic CUAD-shaped dataset, then trains and evaluates for one
epoch with LoRA and with DoRA. It checks that the pipeline runs and that
answer labels point at the right text, not that the model learns anything.

Run:  python -m pytest tests -q
"""

import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from legal_peft.config import Config, load_config  # noqa: E402
from legal_peft.data import build_features, load_cuad  # noqa: E402
from legal_peft.model import load_tokenizer  # noqa: E402
from legal_peft.train import run  # noqa: E402

WORDS = [f"w{i}" for i in range(200)]
CLAUSES = {
    "Governing Law": "this agreement is governed by the laws of delaware",
    "Termination": "either party may terminate on thirty days notice",
    "Exclusivity": "licensee shall not sell competing products",
}


def _make_example(rng: random.Random, title: str, with_answer: bool) -> dict:
    words = [rng.choice(WORDS) for _ in range(rng.randint(120, 200))]
    clause = CLAUSES[title]
    if with_answer:
        pos = rng.randint(10, len(words) - 10)
        words = words[:pos] + clause.split() + words[pos:]
    context = " ".join(words)
    question = f"Highlight the parts related to {title}"
    if with_answer:
        start = context.index(clause)
        answers = {"text": [clause], "answer_start": [start]}
    else:
        answers = {"text": [], "answer_start": []}
    return {"id": f"{title}-{rng.random()}", "title": title, "context": context,
            "question": question, "answers": answers}


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("assets")

    vocab_words = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"] + WORDS
    for text in list(CLAUSES.values()) + ["highlight the parts related to"] + list(CLAUSES):
        vocab_words += text.lower().split()
    vocab = {w: i for i, w in enumerate(dict.fromkeys(vocab_words))}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[BOS] $A", pair="[BOS] $A $B:1", special_tokens=[("[BOS]", vocab["[BOS]"])]
    )
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                     bos_token="[BOS]", eos_token="[EOS]")
    # Questions contain capitalised words; lower-case them through the tokenizer's normalizer.
    from tokenizers import normalizers
    hf_tok.backend_tokenizer.normalizer = normalizers.Lowercase()

    model_dir = root / "tiny-llama"
    hf_tok.save_pretrained(model_dir)
    config = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, pad_token_id=vocab["[PAD]"])
    LlamaModel(config).save_pretrained(model_dir)

    data_dir = root / "cuad"
    data_dir.mkdir()
    rng = random.Random(0)
    for split, n in (("train", 30), ("test", 12)):
        with open(data_dir / f"{split}.json", "w") as f:
            for i in range(n):
                title = list(CLAUSES)[i % 3]
                f.write(json.dumps(_make_example(rng, title, with_answer=(i % 4 != 3))) + "\n")

    return {"model": str(model_dir), "data": str(data_dir), "root": root}


def _cfg(assets, **kw) -> Config:
    base = dict(model_name=assets["model"], dataset_name=assets["data"], dataset_revision=None,
                max_length=64, doc_stride=16, batch_size=8, epochs=1, log_every=5,
                device="cpu", output_dir=str(assets["root"] / "results"),
                target_modules=["q_proj", "v_proj"], gradient_checkpointing=False)
    base.update(kw)
    return Config(**base)


def test_answer_labels_point_at_answer_text(assets):
    cfg = _cfg(assets)
    tokenizer = load_tokenizer(cfg)
    raw = load_cuad(cfg)
    feats = build_features(raw["train"], tokenizer, cfg, "test")
    checked = 0
    for row in feats:
        s, e = row["start_positions"], row["end_positions"]
        if s == 0:
            continue
        example = raw["train"][row["example_id"]]
        span = tokenizer.decode(row["input_ids"][s:e + 1])
        assert span.strip() == example["answers"]["text"][0], (span, example["answers"]["text"][0])
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("method", ["lora", "dora"])
def test_train_and_evaluate(assets, method):
    cfg = _cfg(assets, method=method, neg_ratio=1.0)
    result = run(cfg)
    final = result["final"]
    assert final["eval_loss"] > 0
    assert result["data"]["train_chunks"]["answer_chunks"] > 0
    # Negative downsampling: at most as many no-answer as answer chunks.
    tc = result["data"]["train_chunks"]
    assert tc["chunks"] - tc["answer_chunks"] <= tc["answer_chunks"]
    assert result["parameters"]["trainable_params"] > 0
    with open(os.path.join(cfg.output_dir, "runs.jsonl")) as f:
        assert any(json.loads(line)["run_name"] == cfg.run_name for line in f)


def test_quantization_refused_off_cuda(assets):
    from legal_peft.model import build_model
    from legal_peft.utils import resolve_device

    with pytest.raises(RuntimeError, match="NVIDIA"):
        build_model(_cfg(assets, quant_bits=4), resolve_device("cpu"))


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("method: lora\nrank: 8\n")
    cfg = load_config(str(path), ["rank=16", "method=dora", "train_subset=none",
                                   "target_modules=q_proj,v_proj"])
    assert (cfg.rank, cfg.method, cfg.train_subset, cfg.lora_alpha) == (16, "dora", None, 32)
    assert cfg.target_modules == ["q_proj", "v_proj"]
    assert Config(method="qlora").quant_bits == 4
