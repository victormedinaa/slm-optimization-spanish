# Spanish versus English math accuracy of small language models

[![CI](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

How many MGSM problems does a 0.5B to 3B instruct model lose when the same question is asked in Spanish instead of English, and does 4-bit or 8-bit GGUF quantisation on a laptop CPU widen that gap?

## Status

Work in progress. The evaluation is being rebuilt from scratch; no result in this repository is final.

| Model | Quantisation | English accuracy | Spanish accuracy | Gap (es - en) |
| :--- | :--- | :---: | :---: | :---: |
| pending | F16, Q8_0, Q4_K_M | pending | pending | pending |

An earlier version of this repository reported accuracies of 61.9 % and 38.3 % for fine-tuned Mistral-7B variants. I removed them: no committed code produced them, and the metric behind them was an LLM judge that was told to ignore correctness and never received the question or the answer.

## Try the pipeline

```bash
uv sync
uv run slm-es generate --config configs/smoke.yaml
```

The smoke config replays recorded replies for two synthetic problems written in both languages (not MGSM items) and finishes in under a second on CPU. It writes `runs/smoke/replies.jsonl`, one line per item with the prompt, reply, token count, truncation flag and seconds, and `runs/smoke/run.json`, which holds the resolved config, git commit and dirty flag, seed, Python version and every installed package version.

## Plan

1. A locale-aware exact-answer verifier: Spanish `1.000` is one thousand and `1,5` is one and a half; replies with more than one candidate answer or cut off by the length cap count as wrong.
2. The 250 parallel MGSM test problems in Spanish and English, downloaded at a pinned revision.
3. Greedy zero-shot generation through llama.cpp on CPU for each model, quantisation level and language, one auditable JSON line per item.
4. Accuracy with bootstrap 95 % confidence intervals, paired McNemar tests on the Spanish-minus-English gap, and the minimum detectable effect at n = 250.
5. Training arms (Spanish data curation, verified distillation from a larger teacher, GPTQ) implemented and smoke-tested on CPU; their full runs wait for a GPU.

The closest standard tooling, the `mgsm` tasks of [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/mgsm), reports point accuracy per language. I pair the two languages item by item and test the gap, and I measure it under the GGUF quantisation levels people actually run on laptops.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

`pytest` skips tests marked `slow` or `gpu`. `uv run pre-commit install` enables the hooks.

## Limitations

The headline will use one zero-shot prompt template per language, and MGSM's Spanish problems are translations of English GSM8K problems, so the gap measures translated rather than native Spanish. CPU timings depend on the machine and are reported with the CPU model.

## References

- Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057.

## Licence and citation

MIT, see [LICENSE](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).
