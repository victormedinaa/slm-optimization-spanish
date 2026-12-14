# Spanish versus English math accuracy of small language models

[![CI](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

How many of the 250 MGSM problems does a 0.5B to 3B instruct model lose when the same question is asked in Spanish instead of English, and does 8-bit or 4-bit GGUF quantisation on a laptop CPU widen that gap?

## Headline

The full grid has not been run yet. Every accuracy cell stays `pending` until `results/headline/` exists.

| Model | Quantisation | English | Spanish | Gap (es - en, pp) | 95 % CI | McNemar mid-p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-0.5B-Instruct | F16, Q8_0, Q4_K_M | pending | pending | pending | pending | pending |
| Qwen2.5-1.5B-Instruct | F16, Q8_0, Q4_K_M | pending | pending | pending | pending | pending |
| Qwen2.5-3B-Instruct | Q8_0, Q4_K_M | pending | pending | pending | pending | pending |

Two things are already measured. First, what the test can resolve: with 250 paired items, McNemar's test at alpha 0.05 and power 0.8 detects a gap of 5.6 points if 10 % of items are answered correctly in only one language, and 9.7 points if 30 % are (`results/mde_n250.csv`, from `uv run slm-es mde --output results/mde_n250.csv`). Gaps smaller than that will be reported as unresolved, not as zero. Second, speed: on my Intel Core Ultra 5 238V with 4 threads, shared with other jobs at the time, Qwen2.5-0.5B Q4_K_M generated 14.6 tokens/s on English items and Qwen2.5-3B Q4_K_M 3.2 tokens/s (`results/timing/cells.csv`, three items and one item). At that pace the whole grid is tens of CPU-hours, which is why it is not in this commit.

An earlier version of this repository reported 61.9 % and 38.3 % for fine-tuned Mistral-7B variants. I removed them: no committed code produced them, and the metric behind them was an LLM judge that was told to ignore correctness and never received the question or the answer.

## Run it in two minutes

```bash
uv sync
uv run slm-es evaluate --config configs/smoke.yaml
uv run slm-es report --run-dir runs/smoke
```

The smoke config needs no model and no network. It replays recorded replies for six synthetic problems that I wrote in both languages (they are not MGSM items), for one stub model at two quantisation levels, and runs the real verifier, harness and statistics on them. `runs/smoke/` then holds one JSON line per item and cell, `headline.md`, three CSV files and `gap_vs_quant.png`.

## Running the real grid

Prerequisites: [Ollama](https://ollama.com) running locally (I used 0.40.22) and about 20 GB of disk for the GGUF files (the F16 files are stored twice, once in `data/models/` and once by Ollama).

```bash
uv run slm-es fetch-mgsm
ollama pull hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
uv run slm-es evaluate --config configs/headline.yaml --limit 3
```

`fetch-mgsm` downloads `mgsm_es.tsv` and `mgsm_en.tsv` from google-research/url-nlp at commit `3622039`, refuses them if either SHA-256 differs, and writes 250 parallel items per language to `data/mgsm/items.jsonl`. Before using a model file, `evaluate` checks that its Ollama blob has the SHA-256 pinned in the config; a missing tag fails with the `ollama pull` command to run. The other tags in `configs/headline.yaml` are pulled the same way. Hugging Face's Ollama resolver does not serve Qwen's `fp16` files, so the F16 tags are created with:

```bash
scripts/create_f16_tag.sh Qwen/Qwen2.5-0.5B-Instruct-GGUF 9217f5db79a29953eb74d5343926648285ec7e67 \
  qwen2.5-0.5b-instruct-fp16.gguf 8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc \
  slm-es/qwen2.5-0.5b-instruct:f16
scripts/create_f16_tag.sh Qwen/Qwen2.5-1.5B-Instruct-GGUF 91cad51170dc346986eccefdc2dd33a9da36ead9 \
  qwen2.5-1.5b-instruct-fp16.gguf fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649 \
  slm-es/qwen2.5-1.5b-instruct:f16
```

The script registers the verified file under the chat template of the `Q8_0` tag, so the template is identical at every level. Then:

```bash
uv run slm-es evaluate --config configs/headline.yaml
uv run slm-es report --run-dir results/headline --figure docs/figures/gap_vs_quant.png
```

`evaluate` is resumable: rerunning it skips items already on disk, and it refuses to continue a cell if the prompt, the Ollama version, the chat template or the thread count changed. Every invocation writes `run.json` with the resolved config, git commit, seed, CPU model and package versions.

### A smaller grid for one sitting

`configs/grid_6h.yaml` keeps both languages and all 250 items but only Qwen2.5-0.5B and 1.5B at Q8_0 and Q4_K_M: 8 cells, 2000 replies, about 4.2 GB of GGUF files (2.6 GB if the Q4_K_M tags from the timing passes are already pulled). It caps replies at 384 tokens instead of 512; the longest reply I measured for these two models was 299 tokens.

```bash
uv run slm-es fetch-mgsm
ollama pull hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0
ollama pull hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q8_0
ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
uv run slm-es evaluate --config configs/grid_6h.yaml
uv run slm-es report --run-dir results/grid-6h --figure docs/figures/gap_vs_quant_grid_6h.png
```

Expected duration on my 238V with 4 threads: about 6.4 to 8.4 hours on an otherwise idle machine and 12 to 16 hours while another job holds half the cores. The inputs are the timing passes in `results/timing/` and `results/timing-1.5b/` (`uv run slm-es evaluate --config configs/timing_1.5b.yaml --limit 3`); the range comes from not knowing whether Q8_0 decodes as fast as Q4_K_M or slower in proportion to its file size. The derivation is in `docs/decisions.md`. Check the `truncated` column of `results/grid-6h/cells.csv`: more than a few percent in a cell means the cap changed that cell's accuracy.

## How a reply is scored

```mermaid
flowchart LR
    A[MGSM item, es or en] --> B[fixed zero-shot prompt in the same language]
    B --> C[Ollama, greedy, 512-token cap]
    C --> D{cut by the cap?}
    D -- yes --> T[truncated]
    D -- no --> E[segment after the last final-answer marker or boxed]
    E --> F[numbers parsed under the task locale]
    F --> G{exactly one value?}
    G -- none --> N[no_answer]
    G -- two or more --> M[ambiguous]
    G -- one --> H{equals gold?}
    H -- yes --> OK[correct]
    H -- no --> W[wrong]
```

The prompt asks for a last line `Respuesta final: <número>` or `Final answer: <number>`. Either marker, or a `\boxed{}`, is accepted in either language; the last one in the reply counts. The locale is fixed by the task language and never guessed: in Spanish `1.000` is one thousand, `1,5` is one and a half, `1 000` with an ordinary, no-break (U+00A0) or narrow no-break (U+202F) space is one thousand, and `3 mil` is 3000; in English `1,800` is 1800 and `1.5` is one and a half. A Spanish reply that writes `1.5` is `unparseable`, not 1.5. `entre 10 y 20`, `18 o 20` and `between 5 and 7` are `ambiguous`. Only `correct` counts as a hit; the other verdicts are counted separately in `cells.csv`, which also reports how many failed replies would have passed under the other locale, so the cost of the strict rule is visible. The verifier has 47 Spanish and 44 English table-driven test cases in `tests/test_verifier.py`.

## Statistics

Accuracy CIs and the Spanish-minus-English gap use a percentile bootstrap over items (10,000 resamples, seed 0) that draws item indices once and applies them to both languages, so the pairing is kept. The gap is tested with McNemar's test on the discordant items; I report the exact and the mid-p value. The change of the gap under quantisation, `(es_q - en_q) - (es_F16 - en_F16)`, gets a four-way paired bootstrap CI. Each gap row also carries the minimum detectable effect for its observed discordant rate. The bootstrap is checked against `scipy.stats.bootstrap` and the exact McNemar p-value against `statsmodels`.

## How this differs from existing work

The `mgsm` tasks of [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/mgsm) report point accuracy per language. Marchisio et al. (2024) measure how weight quantisation changes multilingual results, MGSM included, for models of 8B parameters and up, as relative drops. I pair Spanish and English item by item, test the gap with McNemar's test and bootstrap CIs, state what 250 items can resolve, and measure models of 0.5B to 3B at the GGUF levels people run on laptop CPUs.

## Limitations

- One zero-shot prompt template per language. A different instruction could move both languages, and the gap with them.
- MGSM's Spanish problems are human translations of English GSM8K test problems, so the gap measures translated, not native, Spanish. GSM8K is old enough that some models may have seen it in training.
- Ollama renders its own Go chat template, not the Jinja template in the GGUF file; for Qwen2.5 that means no default system prompt.
- Greedy decoding gave identical replies on repeated calls for Qwen2.5-0.5B, but I saw one Qwen2.5-3B reply change between a cold and a warm prompt cache. The stored records are the result; a rerun may differ on a few items.
- CPU timings depend on the machine and on its load; mine was shared with other jobs.
- Number words ("dieciocho") are not parsed and score `no_answer`.
- The 3B F16 file ships in two shards and is not in the grid yet.

## What did not work

Pulling the F16 files through Ollama's `hf.co/<repo>:F16` resolver: Hugging Face answers that the tag is not available, and `FP16` is rejected as not a quantisation scheme, because Qwen names the files `fp16`. The workaround is `scripts/create_f16_tag.sh`, described above.

## Training arms

The original plan of this repository, Spanish data curation and verified distillation fine-tunes followed by GPTQ, is not implemented in this version. It needs a GPU and will reuse the verifier and harness above.

## References

- Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057. MGSM data: [google-research/url-nlp](https://github.com/google-research/url-nlp/tree/3622039cf51f7eeffa58b957332a8e8c337981d7/mgsm), CC BY 4.0.
- Cobbe, K. et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Marchisio, K. et al. (2024). How does quantization affect multilingual LLMs? Findings of EMNLP 2024. arXiv:2407.03211.
- Qwen2.5 GGUF weights: [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) (Apache-2.0), [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) (Qwen Research License). Pinned revisions and file hashes are in [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

`pytest` skips tests marked `slow` or `gpu` and never touches the network. `uv run pre-commit install` enables the hooks.

## Licence and citation

Code under MIT, see [LICENSE](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff). The MGSM data is not redistributed here; it is downloaded from its source under CC BY 4.0.
