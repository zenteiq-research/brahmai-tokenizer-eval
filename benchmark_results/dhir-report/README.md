# Dhir technical report: tokenizer benchmark results

Result files behind the tokenizer comparison in the Dhir technical report,
[*Dhīr: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs*](https://arxiv.org/abs/2612.09052)
(arXiv:2612.09052): every token count, ratio and probe in Section 3 and Appendix A, including
Table A.50 (tokens per 1,000 bytes on identical text for all 19 compared tokenizers) and Figure A.9
(tokens per 1,000 bytes for each of the 22 scheduled Indian languages on IN22-Gen). They were produced
by version 1.0.0 of BrahmAI Tokenizer Eval with `bte reproduce` on the manifest in this folder: 25
tokenizers, 184 pinned corpora, reference tokenizer Dhir-131k.

## Headline results

Pooled token ratio against Dhir-131k on identical text: total tokens of the tokenizer divided by total
tokens of Dhir-131k. Above 1.00 the tokenizer needs more tokens than Dhir-131k; below 1.00, fewer.
A selection of tokenizers and corpus groups; all 25 tokenizers and 12 groups, with 95% bootstrap
intervals and geometric means, are in [`tables/groups_vs_Dhir-131k.md`](tables/groups_vs_Dhir-131k.md).

| Tokenizer | English | Sci. prose | LaTeX source | MATH | Code | Indic-12 | Foreign |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2 | 1.14 | 1.12 | 1.37 | 1.30 | 0.88 | 4.17 | 1.03 |
| Gemma-4 | 1.14 | 1.11 | 1.37 | 1.35 | 1.07 | 1.21 | 0.88 |
| Qwen3.5 | 1.16 | 1.14 | 1.43 | 1.38 | 0.97 | 1.84 | 0.85 |
| o200k | 1.13 | 1.10 | 1.37 | 1.31 | 0.88 | 1.40 | 0.95 |
| Mistral-Nemo | 1.17 | 1.13 | 1.31 | 1.31 | 0.96 | 2.13 | 0.98 |
| Sarvam-30B | 1.14 | 1.11 | 1.37 | 1.35 | 1.07 | 0.98 | 1.74 |
| Sarvam-1 | 1.34 | 1.33 | 1.72 | 1.56 | 1.31 | 1.38 | 3.52 |
| Param-2-17B-A2.4B | 1.39 | 1.31 | 1.45 | 1.39 | 1.04 | 1.04 | 1.55 |
| Evon-v3.3 | 1.17 | 1.13 | 1.31 | 1.31 | 0.96 | 1.75 | 0.98 |
| BrahmicTok-131K | 1.14 | 1.12 | 1.38 | 1.33 | 0.90 | 1.58 | 2.52 |

Groups (members in `manifest.toml`, `[groups]`): English = FLORES-200 and IN22-Gen English;
Sci. prose = PubMed and arXiv abstracts; LaTeX source = arXiv source files; MATH = MATH test set;
Code = Python, C++, C, Java, JavaScript, Rust, Go, COBOL and Fortran; Indic-12 = IN22-Gen Bengali,
Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Tamil, Telugu and Urdu;
Foreign = FLORES-200 German, French, Russian, Chinese, Japanese and Korean.

## Reproduce

```bash
pip install -r requirements.lock && pip install --no-deps -e .
export HF_TOKEN=...      # gated: Llama 3.2, Gemma 3 / 4
bte reproduce benchmark_results/dhir-report/manifest.toml --out results/dhir-report
bte compare benchmark_results/dhir-report results/dhir-report    # identical per-item counts, or exit 1
```

Every tokenizer is pinned to a Hub commit and the SHA-256 of the `tokenizer.json` loaded (o200k by its
vocabulary fingerprint); `reproduce` stops before counting if any file differs from its pin. Token
counts, intervals and every probe except throughput are bit-identical between runs on the same pins and
package versions (`requirements.lock`).

## Files

| Path | Contents |
|---|---|
| `manifest.toml` | the 25 tokenizers with pins, the corpus suite and the report's corpus groups |
| `run.json` | provenance (suite commit, package versions, manifest SHA-256) and per-corpus summaries |
| `tables/` | `per_corpus` (tokens, bytes, tokens per 1,000 bytes, fertility, round-trip failures per tokenizer and corpus), `groups_vs_Dhir-131k` and `ratio_vs_Dhir-131k` (pooled and geometric-mean ratios with intervals), `premium_*` (cost of each language relative to English); `.csv` and `.md` |
| `counts/` | per-item token counts for every corpus, from which all tables are computed |
| `probes.json`, `probes.run.json` | diagnostic probes (missing bytes, lost code points, round trip, digits, special tokens, throughput) and their provenance |

## Tokenizers

The 25 tokenizers compared in the report. Rows of Table A.50 that list several models share one
identical vocabulary.

| Manifest name | Hub repository | Row in Table A.50 |
|---|---|---|
| Dhir-131k | `zenteiq-ai/Dhir-2B` | Dhir 131k (this work) |
| SmolLM2 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | SmolLM2 |
| Granite-3.1-MoE | `ibm-granite/granite-3.1-3b-a800m-base` | Granite 3.1 (3B-A800M) |
| OLMoE-1B-7B | `allenai/OLMoE-1B-7B-0125` | OLMoE (1B-7B) |
| OLMo-2 | `allenai/OLMo-2-0425-1B` | OLMo-2 |
| LFM2.5, LFM2.5-8B-A1B | `LiquidAI/LFM2.5-2.6B`, `LiquidAI/LFM2.5-8B-A1B` | LFM2.5 (2.6B, 8B-A1B) |
| Llama-3.2 | `meta-llama/Llama-3.2-1B` | Llama 3.2, SmolLM3 |
| Mistral-Nemo, Sarvam-M, Krutrim-2 | `mistralai/Mistral-Nemo-Base-2407`, `sarvamai/sarvam-m`, `krutrim-ai-labs/Krutrim-2-instruct` | Mistral NeMo, Sarvam-M, Krutrim-2 |
| Qwen3 | `Qwen/Qwen3-1.7B` | Qwen3 |
| o200k | `tiktoken:o200k_base` | GPT-4o (o200k) |
| Qwen3.5 | `Qwen/Qwen3.5-2B` | Qwen3.5 |
| BLOOM | `bigscience/bloom` | BLOOM |
| Gemma-3, Gemma-4 | `google/gemma-3-1b-pt`, `google/gemma-4-E4B-it` | Gemma 3, Gemma 4 |
| Sarvam-1 | `sarvamai/sarvam-1` | Sarvam-1 (2B) |
| Krutrim-1 | `krutrim-ai-labs/Krutrim-1-instruct` | Krutrim-1 (7B) |
| Param-2-17B-A2.4B | `bharatgenai/Param2-17B-A2.4B-Thinking` | Param-2 (17B-A2.4B) |
| BrahmicTok-131K | `theschoolofai/BrahmicTokenizer-131K` | BrahmicTokenizer-131K |
| Evon-v3.3 | `gnani/gnani-evon-v3.3-30B-A3B` | Gnani Evon v3.3 (30B-A3B) |
| Param-1-2.9B, Param-1-5B | `bharatgenai/Param-1-2.9B-Instruct`, `bharatgenai/Param-1-5B` | Param-1 (2.9B, 5B) |
| Sarvam-30B | `sarvamai/sarvam-30b` | Sarvam-30B (30B-A2.4B), -105B |

Exact repository names and revisions are in `manifest.toml`.

## Notes

* **Dhir-131k** is loaded from the released model repository `zenteiq-ai/Dhir-2B` (the same tokenizer
  ships with `zenteiq-ai/Dhir-5B-A1.7B`). Its `tokenizer.json` differs from the file used while writing
  the report only by a post-processor that adds `<bos>`; the toolkit encodes with
  `add_special_tokens=False`, so every count is identical.
* The per-item counts of all 25 tokenizers on all 184 corpora, every table (including the bootstrap
  intervals) and every probe except throughput are identical to the run the report's numbers were
  generated from (arXiv:2612.09052v1).
* **Throughput** is wall-clock time and varies with the machine and its load. This run measured
  Dhir-131k at 5.66 MB/s on one thread; the report's figures (5.93 MB/s; Llama 3.2: 4.74) come from the
  original run on an Intel Xeon Platinum 8581C and are the ones to cite.
* Ratios are pooled (total tokens over total tokens) unless a column says geometric mean; see
  "Reading results" in the top-level README.

## Citation

```bibtex
@misc{dhir2026,
  title         = {Dh{\=\i}r: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs},
  author        = {Ganesan, Sashikumaar and M, Paranidharan and Choudhary, Pinakin and
                   Sumathi Rajendran, Sushmetha and Raja Karthik, Palakurthi and Tripathi, Shrey and
                   Mohd, Ayaan and Sharma, Vidit and Sharma, Shubhanshu and Singh, Vishal},
  year          = {2026},
  eprint        = {2612.09052},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.09052}
}
```

For the toolkit itself, see "Licence and citation" in the top-level README.
