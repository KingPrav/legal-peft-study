"""CUAD loading and preprocessing.

Contracts are far longer than the model's context window, so every
(question, contract) example is split into overlapping chunks of
`max_length` tokens with `doc_stride` tokens of overlap. Each chunk is
labelled with the token positions of the answer span, or (0, 0) when the
chunk does not contain the answer ("no answer", SQuAD-v2 convention).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from datasets import Dataset, DatasetDict, load_dataset

from .config import Config

# Data subsets are drawn with a fixed seed, independent of the training seed,
# so every run (any method, rank, precision or seed) sees the same examples.
DATA_SEED = 1234

MODEL_COLUMNS = ["input_ids", "attention_mask", "start_positions", "end_positions"]


def load_cuad(cfg: Config) -> DatasetDict:
    """Load CUAD from the Hugging Face Hub, or from a local folder of
    train.json / test.json files with the same columns (used by the tests)."""
    if os.path.isdir(cfg.dataset_name):
        files = {
            "train": os.path.join(cfg.dataset_name, "train.json"),
            "test": os.path.join(cfg.dataset_name, "test.json"),
        }
        raw = load_dataset("json", data_files=files)
    else:
        raw = load_dataset(cfg.dataset_name, revision=cfg.dataset_revision)

    return DatasetDict(
        train=_subset(raw["train"], cfg.train_subset),
        test=_subset(raw["test"], cfg.eval_subset),
    )


def _subset(split: Dataset, n: Optional[int]) -> Dataset:
    if not n or n >= len(split):
        return split
    return split.shuffle(seed=DATA_SEED).select(range(n))


def _tokenize(examples, tokenizer, max_length: int, doc_stride: int):
    questions = [q.strip() for q in examples["question"]]
    return tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second",
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )


def _label_chunks(examples, indices, tokenizer, max_length: int, doc_stride: int):
    enc = _tokenize(examples, tokenizer, max_length, doc_stride)
    sample_map = enc.pop("overflow_to_sample_mapping")
    offsets_all = enc["offset_mapping"]

    starts, ends, example_ids, context_offsets = [], [], [], []
    for i, offsets in enumerate(offsets_all):
        seq_ids = enc.sequence_ids(i)
        sample = sample_map[i]
        answers = examples["answers"][sample]
        example_ids.append(indices[sample])
        # Keep offsets only for context tokens (used later to map spans back to text).
        context_offsets.append([o if s == 1 else None for o, s in zip(offsets, seq_ids)])

        start = end = 0
        if len(answers["answer_start"]) > 0 and 1 in seq_ids:
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])
            ctx_start = seq_ids.index(1)
            ctx_end = len(seq_ids) - 1 - seq_ids[::-1].index(1)
            if offsets[ctx_start][0] <= start_char and offsets[ctx_end][1] >= end_char:
                tok = ctx_start
                while tok <= ctx_end and offsets[tok][0] <= start_char:
                    tok += 1
                start = tok - 1
                tok = ctx_end
                while tok >= ctx_start and offsets[tok][1] >= end_char:
                    tok -= 1
                end = tok + 1
        starts.append(start)
        ends.append(end)

    enc.pop("offset_mapping")
    enc["start_positions"] = starts
    enc["end_positions"] = ends
    enc["example_id"] = example_ids
    enc["context_offsets"] = context_offsets
    return enc


def build_features(split: Dataset, tokenizer, cfg: Config, desc: str) -> Dataset:
    return split.map(
        _label_chunks,
        batched=True,
        with_indices=True,
        remove_columns=split.column_names,
        fn_kwargs=dict(tokenizer=tokenizer, max_length=cfg.max_length, doc_stride=cfg.doc_stride),
        desc=desc,
    )


def downsample_negatives(features: Dataset, neg_ratio: Optional[float], seed: int) -> Dataset:
    """Keep all answer-bearing chunks and `neg_ratio` x as many no-answer chunks."""
    if neg_ratio is None:
        return features
    starts = np.array(features["start_positions"])
    pos_idx = np.flatnonzero(starts > 0)
    neg_idx = np.flatnonzero(starts == 0)
    n_neg = len(neg_idx) if len(pos_idx) == 0 else min(len(neg_idx), int(round(neg_ratio * len(pos_idx))))
    rng = np.random.default_rng(seed)
    keep_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg else np.array([], dtype=int)
    keep = np.sort(np.concatenate([pos_idx, keep_neg]))
    return features.select(keep.tolist())


def chunk_stats(features: Dataset) -> dict:
    starts = np.array(features["start_positions"])
    return {"chunks": int(len(starts)), "answer_chunks": int((starts > 0).sum())}


def prepare_datasets(cfg: Config, tokenizer):
    raw = load_cuad(cfg)
    train_feats = build_features(raw["train"], tokenizer, cfg, "Chunking train")
    eval_feats = build_features(raw["test"], tokenizer, cfg, "Chunking eval")

    stats = {
        "train_examples": len(raw["train"]),
        "eval_examples": len(raw["test"]),
        "train_chunks_before_sampling": chunk_stats(train_feats),
    }
    train_feats = downsample_negatives(train_feats, cfg.neg_ratio, seed=DATA_SEED)
    stats["train_chunks"] = chunk_stats(train_feats)
    stats["eval_chunks"] = chunk_stats(eval_feats)

    train_feats.set_format("torch", columns=MODEL_COLUMNS)
    eval_feats.set_format("torch", columns=MODEL_COLUMNS)
    return train_feats, eval_feats, raw, stats
