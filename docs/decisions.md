# Design decisions

Each entry gives the context, the options I considered, the choice and its consequence. Verification entries carry the date I checked the source.

## Evaluation data: official MGSM TSV files at a pinned commit

Verified 2026-12-14.

- Source: `https://github.com/google-research/url-nlp/tree/3622039cf51f7eeffa58b957332a8e8c337981d7/mgsm`. That commit (2024-05-28) is the latest one touching `mgsm/`, found through the GitHub commits API.
- Licence: `mgsm/LICENSE` is the Creative Commons Attribution 4.0 International Public License. The repository root has no LICENSE file. Required attribution: cite Shi et al. (2022), arXiv:2210.03057, and link the source. The `mgsm/README.md` says the 250 problems come from GSM8K (Cobbe et al. 2021, arXiv:2110.14168) and were translated by human annotators.
- Files: `mgsm_es.tsv` (66,896 bytes, SHA-256 `5bd27ebdf00140cec845c5298dc17715f5cd57d8edda6df1976db40bf3f0750a`) and `mgsm_en.tsv` (61,299 bytes, SHA-256 `50021d0f28cc957edcb44e7806425b1c7fbd648ddcb9e0a8ec689d10e57d40fa`). 250 rows each, two tab-separated fields, no header.
- Parallelism: row k is the same problem in both files, and all 250 gold answers are identical strings across the two files. Every gold is an integer; four are written with `,` thousands separators in both files (`2,125`, `114,200`, `276,000`, `5,600`), so gold parsing is not locale-dependent. One Spanish question holds an unbalanced double quote, so rows are split on the tab, never with a CSV reader.
- Mirror: the Hugging Face dataset `juletxara/mgsm` declares `cc-by-sa-4.0` in its card, unlike the official CC BY 4.0. I use the official files only.
- Choice: both files are committed unchanged in `data/mgsm/` with `ATTRIBUTION.md` (authors, source, commit, licence, checksums), because CC BY 4.0 allows redistribution and a first run then needs no network. Every load checks the two SHA-256 values; `slm-es fetch-mgsm` re-downloads from `raw.githubusercontent.com` at the commit and replaces a local file only when the download verifies.
- Re-verified 2026-12-14 before committing the files: `https://raw.githubusercontent.com/google-research/url-nlp/3622039cf51f7eeffa58b957332a8e8c337981d7/mgsm/LICENSE` (14,990 bytes, SHA-256 `c97deeeca4ae375a0334bc7f7af5f707aabfcec959c53c783b9f8771d28fd5b3`) opens with "Creative Commons Attribution 4.0 International Public License (CC-BY)", and a fresh download of both TSV files matched the pinned checksums.

## Runtime: Ollama over HTTP rather than llama-server or llama-cpp-python

Verified 2026-12-14 on Ollama 0.40.22, the version installed on my laptop.

- Options: `llama-server` (needs a llama.cpp build per platform and a process manager in the harness), `llama-cpp-python` (compiles llama.cpp at install time, slow and fragile in CI), Ollama (one installer, an HTTP API, runs GGUF files through llama.cpp's ggml runner).
- Choice: Ollama's `/api/chat`. It pulls GGUF files straight from Hugging Face as `hf.co/<repo>:<QUANT>`, and `/api/show` exposes the blob path `sha256-<digest>`, which equals the SHA-256 of the GGUF file. I checked this for `qwen2.5-3b-instruct-q4_k_m.gguf`: the blob digest matched the Hugging Face LFS object id `626b4a66...`. The harness therefore refuses any tag whose blob does not match the pinned hash.
- Decoding: `temperature=0`, `top_k=1`, `seed=0`, `num_predict=384` in the headline grid (512 in the timing configs), `num_thread=4`, `num_ctx=2048`. A reply with `done_reason == "length"` hit the cap and is scored `truncated`.
- Chat template: Ollama renders the model's Go template, not the Jinja template in the GGUF metadata. For Qwen2.5 the Go template adds no system message when none is given, whereas the Hugging Face Jinja template inserts a default Qwen system prompt. I send one user message and no system message. Each cell records the template SHA-256 and source in `runtime.json`; it equals the template layer digest `e94a8ecb...` of the Hugging Face manifest for Qwen2.5-0.5B.
- Determinism: three identical requests to Qwen2.5-0.5B Q4_K_M on MGSM item 2 (English) returned the same 223-token reply, and it matched the reply stored by the harness, with and without a cached prompt prefix. An earlier ad-hoc request to Qwen2.5-3B Q4_K_M with a cold cache and then a warm cache gave two different replies with the same final answer. Repeated greedy decoding is therefore not guaranteed to be bit-identical across cache states on this build. The harness asks each prompt once and stores the reply, so the reported numbers are reproducible from the records even where they are not from a rerun.
- Consequence: resuming a cell under a different Ollama version, template or thread count raises an error instead of mixing outputs.

## Models: Qwen2.5 Instruct from the official Qwen GGUF repositories

Verified 2026-12-14 through the Hugging Face model API.

| Repository (revision) | Licence | File | Bytes | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF (`9217f5db79a29953eb74d5343926648285ec7e67`) | Apache-2.0 | qwen2.5-0.5b-instruct-fp16.gguf | 1,266,425,696 | `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc` |
| | | qwen2.5-0.5b-instruct-q8_0.gguf | 675,710,816 | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| | | qwen2.5-0.5b-instruct-q4_k_m.gguf | 491,400,032 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Qwen/Qwen2.5-1.5B-Instruct-GGUF (`91cad51170dc346986eccefdc2dd33a9da36ead9`) | Apache-2.0 | qwen2.5-1.5b-instruct-fp16.gguf | 3,560,416,288 | `fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649` |
| | | qwen2.5-1.5b-instruct-q8_0.gguf | 1,894,532,128 | `d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8` |
| | | qwen2.5-1.5b-instruct-q4_k_m.gguf | 1,117,320,736 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| Qwen/Qwen2.5-3B-Instruct-GGUF (`7dabda4d13d513e3e842b20f0d435c732f172cbe`) | Qwen Research License (non-commercial, research or evaluation use) | qwen2.5-3b-instruct-fp16-0000{1,2}-of-00002.gguf | 3,980,517,664 + 2,820,129,120 | `abfbd756...` and `f54c6311...` |
| | | qwen2.5-3b-instruct-q8_0.gguf | 3,616,088,480 | `6dcc22694c8654b045ec40bbe350212b88893fd9010e8474bae5b19a43578ba1` |
| | | qwen2.5-3b-instruct-q4_k_m.gguf | 2,104,932,768 | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |

- Choice: one family, all from the publisher's own GGUF repositories, so every file can be pinned by hash and size is the only variable within the family. The headline grid uses 0.5B and 1.5B at Q8_0 and Q4_K_M. The 3B rows above record the files I verified and used for one timing pass (`results/timing/`); 3B is out of the headline because it adds an estimated 34 hours of CPU time and is under a non-commercial licence.
- F16: Hugging Face's Ollama resolver answers `F16` with "tag is not available" and `FP16` with "not a valid quantization scheme" for these repositories, because Qwen names the files `fp16`. `scripts/create_f16_tag.sh` downloads the file at the pinned revision, checks its SHA-256, and registers it with `ollama create` using the Modelfile of the `Q8_0` tag, so the chat template is the same at every level. No F16 level is in the headline grid; the script stays for a later run that adds it.
- Dropped for now: Gemma 2 2B it (`google/gemma-2-2b-it-GGUF` is gated behind manual approval, so I could not verify its files); SmolLM2 1.7B Instruct (Apache-2.0, but the official GGUF repository has only Q4_K_M, so there is no quantisation axis); Llama 3.2 1B and 3B Instruct (Meta publishes no GGUF; `bartowski/Llama-3.2-{1B,3B}-Instruct-GGUF` has F16, Q8_0 and Q4_K_M under the Llama 3.2 Community License, but it is a third-party conversion). Adding Llama is a config change once the source is accepted.

## Verifier: locale-strict numbers, one committed answer

- Context: the removed LLM judge was never shown the answer. MGSM needs exact numeric scoring, and Spanish writes `1.000` for one thousand and `1,5` for one and a half.
- Options: parse every number both ways and keep the one matching the gold (inflates accuracy), guess the locale per reply (unstable), or parse under the task language only.
- Choice: the task language fixes the locale. `1.5` in a Spanish reply and `1,5` in an English reply are malformed and score `unparseable`. The final answer is the text after the last "Respuesta final" or "Final answer" marker, or inside the last `\boxed{}`; both markers count in both languages because the marker only locates the answer. The part after the last `=` is kept. More than one distinct value in that segment scores `ambiguous`; a reply cut by the token cap scores `truncated` even if it ends with the right number.
- Consequence: a Spanish reply that writes `$70,000` is scored as 70 and fails. The report counts such replies in `correct_under_other_locale` so the cost of the rule is visible without changing the score. Number words ("dieciocho") are not parsed and score `no_answer`.

## Statistics

- Accuracy CIs and the Spanish-minus-English gap use a percentile bootstrap over items (10,000 resamples, seed 0). Resampling draws item indices once and applies them to every array, so the pairing across languages and quantisation levels is kept.
- The gap is tested with McNemar's test on the discordant items. I report the exact binomial p-value and the mid-p value; the mid-p value is the headline column because the exact test is conservative at small discordant counts.
- The change of the gap under quantisation is `(es_q - en_q) - (es_ref - en_ref)`, the reference being the most precise level evaluated for that model, with a four-way paired bootstrap CI. It has no McNemar analogue, so it carries no p-value.
- The minimum detectable effect uses the normal approximation `(z_0.975 + z_0.8) * sqrt(p_d / n)`, where `p_d` is the observed share of discordant items in the pair. `slm-es mde --items 250 --output results/mde_n250.csv` tabulates it for a range of `p_d`; the gap table uses the observed `p_d` of each pair.

## Results layout

- `results/<run>/<model>/<level>/<language>.jsonl` holds one record per item; `runtime.json` next to it holds the runtime provenance. `run.json` records the latest invocation (config, git SHA and dirty flag, seed, CPU, package versions). Earlier invocations of a resumed run are not kept; `runtime.json` guards the part that matters, the runtime and model file.

## Headline grid: 0.5B and 1.5B at Q8_0 and Q4_K_M

Measured 2026-12-14 on an Intel Core Ultra 5 238V (8 cores) under WSL2, Ollama 0.40.22, 4 threads, while a training job held about 4 cores (load average 4 to 10).

- Context: the first grid I planned (0.5B and 1.5B at F16, Q8_0 and Q4_K_M, plus 3B at Q8_0 and Q4_K_M, 512-token cap) was 40 to 78 CPU-hours. I want a complete result that fits in one sitting: two sizes, two levels, both languages, all 250 items, which is 8 cells and 2000 replies.
- Inputs: `results/timing/` (0.5B Q4_K_M, items 1 to 3) and `results/timing-1.5b/` (1.5B Q4_K_M, items 1 to 3, from `configs/timing_1.5b.yaml`). Rates are generated tokens over wall-clock seconds per reply, so they include prompt processing.
- Reply lengths: 0.5B English 196, 223 and 257 tokens; 1.5B 194 to 299 tokens (mean 244) in both languages; 3B 181 and 329. The 0.5B model answers the Spanish prompt in 7 to 13 tokens with no reasoning ("Respuesta final: $160"), 0.6 to 5.7 s per reply. No reply reached the cap.
- Rates: 0.5B Q4_K_M 14.6 tokens/s pooled over its English cell (20.4 on its fastest reply); 1.5B Q4_K_M 6.8 pooled (14.2 fastest). The fastest single reply is my proxy for an idle machine; I have no idle measurement. I did not pull the Q8_0 files for timing. I scale their rate by file size (Q8_0 is 1.38 times the 0.5B Q4_K_M file and 1.70 times the 1.5B one), which assumes decoding is memory-bound. Q8_0 kernels are cheaper per weight than Q4_K, so that is the pessimistic end; the optimistic end is Q8_0 as fast as Q4_K_M.
- Estimate (hours; 0.5B Q8_0, 0.5B Q4_K_M, 1.5B Q8_0, 1.5B Q4_K_M; total):

| Machine | Q8_0 rate assumption | 0.5B Q8_0 | 0.5B Q4_K_M | 1.5B Q8_0 | 1.5B Q4_K_M | Total |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Shared, as measured | file-size scaling | 1.7 | 1.3 | 8.4 | 5.0 | 16.4 |
| Shared, as measured | same as Q4_K_M | 1.3 | 1.3 | 5.0 | 5.0 | 12.4 |
| Idle proxy (fastest reply) | file-size scaling | 1.2 | 0.8 | 4.0 | 2.4 | 8.4 |
| Idle proxy (fastest reply) | same as Q4_K_M | 0.8 | 0.8 | 2.4 | 2.4 | 6.4 |

  Each cell is 250 x (mean reply tokens / rate), with the 0.5B Spanish cell taken as 250 x measured seconds per reply.
- Levers considered: a token cap below the typical reply (256 would have cut 3 of the 6 measured 1.5B replies, so accuracy would measure truncation); a shorter prompt (changes the experiment); more threads (untested; the 238V has 4 performance and 4 low-power cores and I could not time 8 threads while the other job ran); dropping items or factors (excluded by the design).
- Choice: `configs/grid_6h.yaml` keeps the prompt, `num_thread=4` and `num_ctx=2048` of the earlier plan and lowers `max_new_tokens` from 512 to 384. 384 is 1.28 times the longest reply measured for these two models; it changes the expected time very little and bounds the cost of a reply that loops until the cap. The report's `truncated` column per cell is the diagnostic; if it exceeds a few percent in any cell, the cap is biting and the cell should be rerun at 512 under a new run name.
- Consequence: on measured inputs the grid does not fit in 6 hours on a shared machine. On an idle machine it takes about 6.4 to 8.4 hours depending on the Q8_0 speed. The run is resumable, and the 0.5B Q8_0 cell runs first, so its `mean_seconds` after a few minutes settles which end of the range applies. `configs/headline.yaml` is a copy of `configs/grid_6h.yaml` (a test checks they load to the same config), so both write to `results/grid-6h`.
