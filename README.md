# Spanish versus English math accuracy of small language models

[![CI](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/slm-optimization-spanish/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)

How many of the 250 MGSM problems does a 0.5B or 1.5B instruct model lose when the same question is asked in Spanish instead of English, and does 4-bit GGUF quantisation on a laptop CPU widen that gap compared with 8-bit?

## Headline

Both models lose a large, significant share of MGSM problems in Spanish. Qwen2.5-0.5B-Instruct drops from 39.2 % to 5.2 % at Q8_0, and Qwen2.5-1.5B-Instruct from 70.0 % to 54.4 %. Part of the 0.5B gap is instruction following rather than arithmetic: in Spanish the model mostly skips the requested reasoning and writes only the final line. Its median Spanish reply is 10 tokens at Q8_0 against 258 in English, and 167 of its 250 Spanish replies are under 40 tokens (11 tokens and 150 replies at Q4_K_M; `median_tokens` and `short_replies` in `cells.csv`).

I checked every conclusion under two scoring rules: the strict rule, which needs a final-answer marker, and a lenient reading that also takes the last number of a reply without one. Three conclusions hold under both. All four gaps are significant. No change of the gap from Q8_0 to Q4_K_M is resolved, since every interval includes zero. Q4_K_M costs the 1.5B model 10.4 pp in Spanish. Part of that cost is the token cap, which truncates 47 of its Spanish replies against 26 under Q8_0: on the 189 items complete at both levels the change is -6.9 pp [-13.8, 0.0], mid-p 0.049, which misses the Bonferroni threshold (`results/grid-6h/quant_effects_untruncated.csv`). One conclusion depends on the rule: the 1.5B English drop under Q4_K_M is -15.2 pp strictly but -4.0 pp and not significant leniently, because most of it is replies that stop using the marker. The same replies flip the sign of the 1.5B gap change, from +4.8 pp (narrower under 4-bit) to -6.4 pp (wider).

![Spanish minus English accuracy with 95 % bootstrap CIs per quantisation level](docs/figures/gap_vs_quant.png)

Spanish versus English, 250 paired items per row, greedy decoding, one run (`results/grid-6h/gaps.csv`, also `headline.md`):

| Model | Quantisation | English | Spanish | Gap (es - en, pp) | 95 % CI (pp) | Correct only in es / only in en | McNemar mid-p | MDE (pp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-0.5B-Instruct | Q8_0 | 39.2 % | 5.2 % | -34.0 | [-40.4, -27.6] | 6 / 91 | 7.1e-21 | 11.0 |
| Qwen2.5-0.5B-Instruct | Q4_K_M | 36.0 % | 5.2 % | -30.8 | [-37.6, -24.0] | 10 / 87 | 9.9e-17 | 11.0 |
| Qwen2.5-1.5B-Instruct | Q8_0 | 70.0 % | 54.4 % | -15.6 | [-21.6, -9.6] | 13 / 52 | 7.2e-7 | 9.0 |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 54.8 % | 44.0 % | -10.8 | [-18.0, -4.0] | 28 / 55 | 0.0030 | 10.2 |

Q4_K_M minus Q8_0 on the same items (`results/grid-6h/quant_effects.csv` and `gap_changes.csv`):

| Model | Spanish accuracy (pp) | English accuracy (pp) | Change of the gap (pp) |
| :--- | :---: | :---: | :---: |
| Qwen2.5-0.5B-Instruct | 0.0 [-3.2, +3.2], mid-p 1.0 | -3.2 [-9.6, +3.2], mid-p 0.34 | +3.2 [-4.4, +10.4] |
| Qwen2.5-1.5B-Instruct | -10.4 [-16.4, -4.4], mid-p 0.0011 | -15.2 [-20.8, -9.6], mid-p 4.6e-7 | +4.8 [-3.2, +12.8] |

Brackets are 95 % paired bootstrap CIs. The change of the gap is `(es_Q4 - en_Q4) - (es_Q8 - en_Q8)`; it has a CI and no test. Read the table this way:

- All four language gaps are significant. With eight McNemar tests in the two tables, a Bonferroni threshold of 0.05 / 8 = 0.00625 still keeps all four gaps and both 1.5B quantisation effects.
- The 0.5B model is not affected by Q4_K_M within what 250 items resolve: English -3.2 pp against an MDE of 9.2 pp, Spanish 0.0 pp against 4.5 pp. This is "not detected", not "no effect".
- 42 of 250 1.5B Q4_K_M English replies score `no_answer`, against 1 at Q8_0 (`no_answer` column of `cells.csv`). Many end with the gold value as their last number, in a sentence such as "Sophia can drive 300 miles", and no final-answer marker; the lenient reading below scores 28 of the 42 correct.
- The gap change of +3.2 and +4.8 pp is smaller than the CI half-width of about 7 to 8 pp, so this grid cannot say whether 4-bit quantisation changes the Spanish penalty.

**Scoring-rule check.** The strict rule stays the primary metric. The lenient reading changes only one thing: a complete reply without a final-answer marker or `\boxed{}` is scored by its last number, parsed under the task locale with the same number rules (`slm_es.lenient`). It lifts 1.5B Q4_K_M English from 54.8 % to 66.0 % and 0.5B Q8_0 English from 39.2 % to 45.2 %; 0.5B Q4_K_M moves by 2.8 pp in English and 0.4 pp in Spanish, and the other four cells do not move (`lenient_accuracy` in `cells.csv`). The same tests on the lenient verdicts (`lenient_gaps.csv`, `lenient_quant_effects.csv`, `lenient_gap_changes.csv`):

| Model | Quantisation | English | Spanish | Gap (es - en, pp) | 95 % CI (pp) | Correct only in es / only in en | McNemar mid-p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-0.5B-Instruct | Q8_0 | 45.2 % | 5.2 % | -40.0 | [-46.8, -33.2] | 5 / 105 | 1.0e-25 |
| Qwen2.5-0.5B-Instruct | Q4_K_M | 38.8 % | 5.6 % | -33.2 | [-40.0, -26.4] | 10 / 93 | 2.9e-18 |
| Qwen2.5-1.5B-Instruct | Q8_0 | 70.0 % | 54.4 % | -15.6 | [-21.6, -9.6] | 13 / 52 | 7.2e-7 |
| Qwen2.5-1.5B-Instruct | Q4_K_M | 66.0 % | 44.0 % | -22.0 | [-28.8, -15.6] | 14 / 69 | 4.1e-10 |

| Model | Spanish accuracy (pp) | English accuracy (pp) | Change of the gap (pp) |
| :--- | :---: | :---: | :---: |
| Qwen2.5-0.5B-Instruct | +0.4 [-2.8, +3.6], mid-p 0.81 | -6.4 [-12.8, 0.0], mid-p 0.046 | +6.8 [-0.8, +14.0] |
| Qwen2.5-1.5B-Instruct | -10.4 [-16.4, -4.4], mid-p 0.0011 | -4.0 [-9.2, +1.2], mid-p 0.14 | -6.4 [-14.4, +1.6] |

- Hold under both rules: all four gaps pass the Bonferroni threshold; the 1.5B Spanish quantisation effect passes it; both gap-change intervals include zero.
- Flip: the 1.5B English quantisation effect shrinks from -15.2 pp (mid-p 4.6e-7) to -4.0 pp (mid-p 0.14), and the 1.5B gap change goes from +4.8 to -6.4 pp. The strict reading says 4-bit narrows the 1.5B gap, the lenient one says it widens it, and neither interval excludes zero.
- The 0.5B English quantisation effect grows from -3.2 to -6.4 pp under the lenient reading. Its mid-p of 0.046 does not pass the Bonferroni threshold.

**What 250 items resolve.** The MDE column is the smallest paired difference McNemar's test detects at two-sided alpha 0.05 with power 0.8, from the normal approximation `(z_0.975 + z_0.8) * sqrt(p_d / n)` with n = 250 and `p_d` the discordant-pair rate observed in that comparison (for 0.5B Q8_0, (6 + 91) / 250 = 0.388, giving 11.0 pp). The formula is in `slm_es.stats.paired_minimum_detectable_effect` and tested in `tests/test_stats.py`; the second-order term is dropped. Because `p_d` is taken from the data, the MDE describes the design at the observed disagreement level, not the power of the tests already run. For other disagreement levels, `results/mde_n250.csv` (`uv run slm-es mde --output results/mde_n250.csv`) gives 5.6 pp at `p_d` = 0.10 and 9.7 pp at 0.30.

**Number formats.** Spanish replies are scored by Spanish number rules only. The `correct_under_other_locale` column of `cells.csv` counts failed Spanish replies that English rules would have accepted: 0 and 1 for 0.5B (Q8_0, Q4_K_M) and 1 and 2 for 1.5B, so the strict rule costs at most 2 items (0.8 pp) in any cell. A further 9 to 13 Spanish replies per cell are `unparseable` under either reading; English cells have none.

**Truncation.** The 384-token cap cut 14 to 47 replies per cell (`truncated` column), most in 1.5B Q4_K_M Spanish (47, 18.8 %). Truncated replies count as wrong, so every accuracy above is accuracy within 384 tokens.

Every number above is recomputed from the committed replies, without a model, by:

```bash
uv run slm-es report --run-dir results/grid-6h --figure docs/figures/gap_vs_quant.png
```

The replies were generated at commit `ba9e6bc` on a clean tracked tree (`results/grid-6h/run.json`) and the statistics computed at `cb35bf5` (`results/grid-6h/report.json`, which also stores the SHA-256 of every record file it read). The run used my Intel Core Ultra 5 238V with 4 threads; `cells.csv` holds the speed of each cell, which depended on other load on the machine and is not a benchmark.

An earlier version of this repository reported 61.9 % and 38.3 % for fine-tuned Mistral-7B variants. I removed them: no committed code produced them, and the metric behind them was an LLM judge that was told to ignore correctness and never received the question or the answer.

## Run it in two minutes

```bash
uv sync
uv run slm-es evaluate --config configs/smoke.yaml
uv run slm-es report --run-dir runs/smoke
```

The smoke config needs no model and no network. It replays recorded replies for six synthetic problems that I wrote in both languages (they are not MGSM items), for one stub model at two quantisation levels, and runs the real verifier, harness and statistics on them. `runs/smoke/` then holds one JSON line per item and cell, `headline.md`, `cells.csv`, three strict and three `lenient_` comparison CSV files, `quant_effects_untruncated.csv`, `report.json` and `gap_vs_quant.png`.

## Running the headline grid

The headline grid is Qwen2.5-0.5B and 1.5B Instruct at Q8_0 and Q4_K_M, both languages, all 250 items: 8 cells and 2000 replies, greedy decoding, a 384-token cap. It is defined in `configs/grid_6h.yaml`; `configs/headline.yaml` is the same file, and a test keeps them identical, so either writes to `results/grid-6h/`.

Prerequisites: [Ollama](https://ollama.com) running locally (I used 0.40.22) and about 4.2 GB of disk for the four GGUF files.

```bash
ollama pull hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0
ollama pull hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q8_0
ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
uv run slm-es evaluate --config configs/grid_6h.yaml
uv run slm-es report --run-dir results/grid-6h --figure docs/figures/gap_vs_quant.png
```

The MGSM files are in `data/mgsm/`, unchanged from google-research/url-nlp at commit `3622039` (CC BY 4.0, see `data/mgsm/ATTRIBUTION.md`). `evaluate` checks both against their pinned SHA-256 before reading them; `uv run slm-es fetch-mgsm` re-downloads them and replaces the local copies only if the checksums match. Before using a model file, `evaluate` checks that its Ollama blob has the SHA-256 pinned in the config; a missing tag fails with the `ollama pull` command to run. Add `--limit 3` to `evaluate` for a first look at three items per cell.

`evaluate` is resumable: rerunning it skips items already on disk, and it refuses to continue a cell if the prompt, the Ollama version, the chat template or the thread count changed. Every invocation writes `run.json` with the resolved config, git commit, seed, CPU model and package versions.

Before the run I estimated 6.4 to 8.4 hours on an otherwise idle machine and 12 to 16 hours while another job holds half the cores. The inputs are the timing passes in `results/timing/` and `results/timing-1.5b/` (`uv run slm-es evaluate --config configs/timing_1.5b.yaml --limit 3`); the range comes from not knowing whether Q8_0 decodes as fast as Q4_K_M or slower in proportion to its file size. The derivation is in `docs/decisions.md`. The cap is 384 tokens because the longest 0.5B or 1.5B reply in the timing passes was 299. In the full grid it cut up to 18.8 % of a cell (see Truncation above), so the timing passes underestimated reply length.

## How a reply is scored

```mermaid
flowchart LR
    A[MGSM item, es or en] --> B[fixed zero-shot prompt in the same language]
    B --> C[Ollama, greedy, 384-token cap]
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

The prompt asks for a last line `Respuesta final: <número>` or `Final answer: <number>`. Either marker, or a `\boxed{}`, is accepted in either language; the last one in the reply counts. The locale is fixed by the task language and never guessed: in Spanish `1.000` is one thousand, `1,5` is one and a half, `1 000` with an ordinary, no-break (U+00A0) or narrow no-break (U+202F) space is one thousand, and `3 mil` is 3000; in English `1,800` is 1800 and `1.5` is one and a half. A Spanish reply that writes `1.5` is `unparseable`, not 1.5. `entre 10 y 20`, `18 o 20` and `between 5 and 7` are `ambiguous`. Only `correct` counts as a hit; the other verdicts are counted separately in `cells.csv`, which also reports how many failed replies would have passed under the other locale, so the cost of the strict rule is visible, and `lenient_accuracy`, the marker-free reading of the scoring-rule check above. The verifier has 47 Spanish and 44 English table-driven test cases in `tests/test_verifier.py`.

## Statistics

Accuracy CIs and the Spanish-minus-English gap use a percentile bootstrap over items (10,000 resamples, seed 0) that draws item indices once and applies them to both languages, so the pairing is kept. The gap is tested with McNemar's test on the discordant items; I report the exact and the mid-p value. The change of the gap from Q8_0 to Q4_K_M, `(es_Q4 - en_Q4) - (es_Q8 - en_Q8)`, gets a four-way paired bootstrap CI. The accuracy change from Q8_0 to Q4_K_M in each language gets its own paired bootstrap CI and McNemar test. Each gap and quantisation-effect row also carries the minimum detectable effect for its observed discordant rate; the gap-change rows have no test and no MDE. The bootstrap is checked against `scipy.stats.bootstrap` and the exact McNemar p-value against `statsmodels`.

## How this differs from existing work

The `mgsm` tasks of [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/mgsm) report point accuracy per language. Marchisio et al. (2024) measure how weight quantisation changes multilingual results, MGSM included, for models of 8B parameters and up, as relative drops. I pair Spanish and English item by item, test the gap with McNemar's test and bootstrap CIs, state what 250 items can resolve, and measure models of 0.5B and 1.5B at the GGUF levels people run on laptop CPUs.

## Limitations

- One zero-shot prompt template per language. A different instruction could move both languages, and the gap with them.
- MGSM's Spanish problems are human translations of English GSM8K test problems, so the gap measures translated, not native, Spanish. GSM8K is old enough that some models may have seen it in training.
- Ollama renders its own Go chat template, not the Jinja template in the GGUF file; for Qwen2.5 that means no default system prompt.
- Greedy decoding gave identical replies on repeated calls for Qwen2.5-0.5B, but in a timing pass I saw one Qwen2.5-3B reply change between a cold and a warm prompt cache. The stored records are the result; a rerun may differ on a few items.
- CPU timings depend on the machine and on its load; mine was shared with other jobs.
- Number words ("dieciocho") are not parsed and score `no_answer`.
- One greedy run per cell, so the CIs cover item sampling, not run-to-run variation.
- No F16 level. The gap change compares 4-bit with 8-bit, not with the unquantised weights.
- Qwen2.5-3B was dropped for compute (an estimated 34 more hours on my shared machine at Q8_0 and Q4_K_M) and licence reasons (Qwen Research License, non-commercial).

## What did not work

Pulling the F16 files through Ollama's `hf.co/<repo>:F16` resolver: Hugging Face answers that the tag is not available, and `FP16` is rejected as not a quantisation scheme, because Qwen names the files `fp16`. `scripts/create_f16_tag.sh` downloads the file at the pinned revision, checks its SHA-256 and registers it with `ollama create`; it is untested end to end and not used by the headline grid.

## Training arms

The original plan of this repository, Spanish data curation and verified distillation fine-tunes followed by GPTQ, is not implemented in this version. It needs a GPU and will reuse the verifier and harness above.

## References

- Shi, F. et al. (2022). Language models are multilingual chain-of-thought reasoners. arXiv:2210.03057. MGSM data: [google-research/url-nlp](https://github.com/google-research/url-nlp/tree/3622039cf51f7eeffa58b957332a8e8c337981d7/mgsm), CC BY 4.0.
- Cobbe, K. et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Marchisio, K. et al. (2024). How does quantization affect multilingual LLMs? Findings of EMNLP 2024. arXiv:2407.03211.
- Qwen2.5 GGUF weights: [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Apache-2.0. Pinned revisions and file hashes are in [docs/decisions.md](docs/decisions.md).

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

`pytest` skips tests marked `slow` or `gpu` and never touches the network. `uv run pre-commit install` enables the hooks.

## Licence and citation

Code under MIT, see [LICENSE](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff). The MGSM files in `data/mgsm/` are by Shi et al. (2022) and redistributed unchanged under CC BY 4.0; `data/mgsm/ATTRIBUTION.md` gives the source and licence.
