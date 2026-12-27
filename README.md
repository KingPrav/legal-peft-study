# LoRA vs QLoRA vs DoRA on Legal Contract QA (CUAD)

A controlled comparison of parameter-efficient fine-tuning methods for extractive
question answering over legal contracts, using the
[CUAD](https://huggingface.co/datasets/theatticusproject/cuad-qa) dataset.

**Status: work in progress.** The training pipeline is built and tested. Full evaluation and experiment runs are next (see the [roadmap](#roadmap)), so there are no results yet.

The study compares accuracy against cost (peak GPU memory and training time) along
three factors:

| Factor | Values |
|---|---|
| Adapter | LoRA, DoRA |
| Base model precision | 16-bit, 8-bit, 4-bit (4-bit LoRA = QLoRA) |
| Adapter rank | e.g. 8, 16, 64 |

Each setting is repeated with several random seeds.

## Project layout

```
configs/                 run settings (YAML)
  dev_mac.yaml           Mac / CPU development: small model, 16-bit
  colab_t4.yaml          free Colab T4: 1.5B model, 4-bit
  a100_llama8b.yaml      study-scale runs: Llama-3.1-8B
src/legal_peft/
  config.py              every run option and its default
  data.py                CUAD loading, chunking, answer labels, negative sampling
  model.py               base model + span head, LoRA/DoRA adapter, quantization
  train.py               training loop, evaluation, results logging
  utils.py               device/dtype selection, seeding, memory stats
scripts/train.py         run one experiment from the command line
tests/test_pipeline.py   offline end-to-end test on a tiny model
legal_peft_study.ipynb   Colab launcher
```

## Running

### On a Mac (development)

Apple Silicon runs 16-bit LoRA/DoRA on small models through PyTorch's MPS
backend. 4-bit and 8-bit quantization (bitsandbytes) needs an NVIDIA GPU, so
QLoRA runs are refused on a Mac.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --config configs/dev_mac.yaml
```

### On Colab or another CUDA GPU

Open `legal_peft_study.ipynb` in Colab, pick a config and overrides, and run all
cells. Results are saved to Google Drive. From a terminal:

```bash
python scripts/train.py --config configs/colab_t4.yaml --set method=dora --set rank=16
```

Any option in `src/legal_peft/config.py` can be overridden with `--set key=value`.

### Tests

```bash
pip install pytest
python -m pytest tests -q
```

The tests build a tiny random model and a synthetic dataset, so they run offline
on CPU in a few seconds.

## Results

Each run appends one line to `<output_dir>/runs.jsonl`. The line holds the full
config, environment (GPU, library versions), data statistics, parameter counts,
per-epoch metrics, training time and peak memory.

Peak memory and time are only comparable between runs on the same GPU type.
Numbers from Mac development runs are not part of the study.

## Method notes

- **Model.** Decoder-only LLMs have no extractive-QA head, so a linear layer
  predicts start and end logits per token. Only the adapter and this head are
  trained.
- **Chunking.** Contracts are split into overlapping windows (`max_length`,
  `doc_stride`). A chunk without the answer is labelled "no answer" (position 0).
- **Negative sampling.** Most chunks contain no answer. Training keeps every
  answer chunk plus `neg_ratio` no-answer chunks per answer chunk. Evaluation keeps
  all chunks.
- **Fixed data.** Train and eval subsets are drawn with a fixed seed, so every run
  sees the same examples regardless of its training seed.

## Roadmap

- [x] **Phase 1 – correct pipeline.** Package structure, device auto-detection,
      fixed model loading, negative sampling, persistent results.
- [ ] **Phase 2 – real evaluation.** Aggregate chunk predictions per contract and
      question; report SQuAD-style EM/F1 plus CUAD's AUPR and precision at 80%
      recall. Add a fully fine-tuned RoBERTa-base baseline.
- [ ] **Phase 3 – experiment runner.** Sweep the grid of methods, precisions,
      ranks and seeds; resume after interruptions.
- [ ] **Phase 4 – runs.** Execute the grid on a single GPU type.
- [ ] **Phase 5 – analysis.** Accuracy vs. memory and vs. time; effect of rank.
