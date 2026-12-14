# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark — Complete Optimization Log

> **Hardware:** NVIDIA DGX Spark (GB10 `sm_121`, `121.6 GiB` UMA, `273 GB/s`)
>
> **Target Model:** `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503ca`, `1207` embedded MTP) + unquantized BF16 N-gram PLE from `Qwen/Qwen4-35B-A3B`
>
> **Engine Base:** `ashhart/TensorFold` (`3d0b1b50`) + sequential patches `0001..0022`
>
> **Initial measurements:** 2026-12-10
>
> **Method:** Rates and scores come from measurements on this DGX Spark. Derived estimates and excluded runs are identified in the dated entries.

**December 14, 2026 · Stable release on hold.** The v1.6.0-rc.1 coding preset and the v1.5.0 defaults each lost their CUDA context in a long session. The two configurations share the same 22 engine patches. One coding session finished successfully on a different workload. The [session results](#2026-12-14--current-chronos-workload-and-release-status) explain why faster first tokens on fresh servers leave the reliability question open.

---

## Cumulative Trajectory (`v1.0.0` → `v1.5.0`)

| Milestone | Key Change | Prose `c1/c2/c4` (`tok/s`) | Code `c1/c2/c4` (`tok/s`) | Cold Prefill (`64K` / `256K`) | `tool_bench` (`json_4s` / `tool_4s`) | `900K` Needle | Container / CVEs | Quality (`Tool` / `SixCat` / `Chronos` / `LCE`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.0.0`** (`0001..0012`) | Official FP8+F32, 1M×4 FP8 KV, RadixArk DFlash2, BF16 PLE (`0012`) | `52.2 / 98.5 / 182.6` | `46.2 / 88.2 / 164.5` | `4,217*` / `3,456` | — | `415.2 s` (`3/3`) | `24.58 GB` / `716` | `91` / `75.8%` / `80` (`v0.1`) / — |
| **`v1.1.0`** (`+0013..0014`) | NVFP4 DFlash2, 1-wave HC, `fn_hcn_down_one2`, TC `fn_qsa_scores_hmma`, async PLE | `60.9 / 111.4 / 200.8` | `55.5 / 104.4 / 181.2` | `4,641` / `4,153` | `219.8` / `144.4` | `293.3 s` (`+41.6%`) | `24.58 GB` / `716` | `91` / `75.8%` / `80` (`v0.2`) / — |
| **`v1.2.0`** (Chainguard) | 3-layer zero-shell Chainguard runtime + CycloneDX 1.6 AI-BOM | `60.1 / 109.4 / 197.1` | `54.6 / 102.6 / 178.3` | `4,641` / — | `219.8` / `144.4` | `298.4 s` | **`786.7 MB` / `0`** (`31.2×` smaller) | `91` / `75.8%` / `80` (`0` tok diff across 13.9M+ tok) |
| **`v1.3.0`** (`+0015..0017`) | GPU xgrammar mask, eager `pread`, `fn_attn_fused_kv8_g8`, `solo=8192` | `61.0 / 111.0 / 199.6` | `55.4 / 104.2 / 180.3` | **`5,066`** / **`4,666`** | `242.5` / `154.7` | **`269.7 s`** (`-145.5 s` vs v1.0) | `787.3 MB` / `0` | `91` / `75.8%` (`-530 s`) / `89` (`v0.3` `13.1M`) / **`37/38`** (`5/6`) |
| **`v1.4.0`** (`THINKING_GOVERNOR=1`) | Opt-in `B=8192, R=4096, LG=1, TTC=1` + `tools/local_coding_eval.py` | *(same as v1.3.0)* | *(same)* | *(same)* | *(same)* | *(same)* | `787.3 MB` / `0` | `91` / `75.8%` (`0T`, `-36.3%` tok) / **`97`** (`0T`, `13.1M`) / `30/34` |
| **`v1.5.0` Pure Default** (`+0018..0022` + `1207` MTP) | `Qwen4 1207` Embedded MTP (`DRAFTS=4`) + `0022` (`snap_fork`, `m<=5` QSA) | **`73.4 / 139.1 / 253.3`** | **`62.0 / 118.2 / 216.3`** | `4,723` / `4,084` (`62.4` dec @ 256K!) | **`309.8`** / **`323.1`** (**`2.09×`**!) | `295.8 s` (`3/3`, peak `55.4 GiB`) | **`787 MB` / `0`** | `91` (`-25%` wall) / `75.83%` (`+24%` spd) / `77` (`+51%` dec, `14.6M`) / `30/34` |
| **`v1.5.0` Smart `8K`** (`THINKING_GOVERNOR=auto`) | `--reasoning-effort auto` (`8192,16384,24576`) + `AUTO_THINK_LANDING` + `ANSWER_TEMP=0.0` | **`73.4 / 139.1 / 253.3`** | **`62.0 / 118.2 / 216.3`** | `50.5×` warm fork (`0.12 s`) | **`309.8`** / **`323.1`** | — | **`787 MB` / `0`** | **`91`** (`384 s`) / **`77.50%`** (`+1.67`) / **`87`** (`1T`, `43.0 tok/s`, `14.6M`) / **`35/38` (`92.1%`, `1,277 s`)** |

*\*`v1.0.0` peak prefill `4,217 tok/s` was at `8K`. Chronos `v0.3.0` corpus grew from `13.12M` to `14.61M` prompt tokens on 2026-12-08 19:11; `v1.5.0` comparisons are strictly apples-to-apples within the `14.61M` corpus.*

---

## Part I — Successful (Kept) Optimizations

### A. Precision, Memory Layout & Drafter Architecture

| # | Optimization | Patch / Version | Measured Win | Exactness / Trade-Off |
|---|---|---|---|---|
| **S1** | **Official FP8 + F32 scales + 1M×4 FP8 KV + Blackwell FP8 MoE + native DFlash2** | `0001..0011` (`v1.0.0`) | Admits official `Qwen/Qwen4-35B-A3B-FP8` with `F32` `weight_scale_inv`, fits `1M × 4` FP8 KV in `121.6 GiB` UMA, honors DFlash2 `is_causal` with CUDA graph capture (`52.2 / 98.5 / 182.6 tok/s`). | `100%` bit-exact (`serial == nodraft == conc`). |
| **S2** | **Unquantized BF16 N-gram PLE NVMe Streaming (`BF16_NGRAM=1`)** | `0012` (`v1.0.0`) | Streams 128 unquantized BF16 `ngram_embedding` shards via zero-copy `pread` with **0 extra GPU VRAM** (`37.72 GiB`): SixCat **`+4.1 pp`** (`75.8%`, Code **`+25 pp`**), **`-18.1%` fewer completion tokens** (`-111,314` saved across 3 suites), **`+9.5%–11.3%`** decode, Tool Eval warnings `2 → 1`. | Costs `+38.4 GiB` NVMe (`BF16_NGRAM=0` fallback kept). |
| **S3** | **`Qwen/Qwen4-35B-A3B-FP8 @ 96ea0a8503ca` (`1207` Embedded MTP, `TF_FLASHNEXT_DRAFTS=4`)** | `v1.5.0` | **Single biggest decode leap of the entire project:** Prose **`73.4 / 139.1 / 253.3 tok/s`** (`+19.1% / +23.9% / +27.0%` vs RadixArk DFlash2), Code **`62.0 / 118.2 / 216.3 tok/s`** (`+11%–20%`), **`tool_4s` `323.1 tok/s` (`2.09×` vs `v1.3.0`!)**, `json_4s` `309.8 tok/s` (`+27.8%`), **`64K` `82.24 tok/s` (`+51.2%`)**, **`128K` `71.48 tok/s` (`+38.1%`)**, **`256K` `62.41 tok/s` (`+20.1%`)**, **`512K` `58.40 tok/s` (`+17.7%`)**, Chronos decode **`+50.9%`** (`42.7 tok/s`), SixCat **`+24.1%`**, Tool Eval wall **`-25%`** (`363 s`). Eliminates `790 MB` separate drafter download. | `100.00%` bit-exact (`56e78b88`/`7c7b3c9e`; exact 6/6 SixCat & 5/5 Chronos pillar parity). Small trade-off: `~6.8%` slower cold prefill (`+0.9–1.9 s` at 64K–128K) & `+1.11 GiB/stream` FP8 KV at `1M` (`512K × 4` or `1M × 3` fits with `RESERVE=8` + `12–36 GiB` cache). |
| **S4** | **Serving Memory Presets (`PRESET=default\|512k\|1m-3x\|1m-2x`)** | `v1.0.0` / `v1.5.0` | Orthogonal sizing of context, concurrency, and GDN checkpoint cache (`default`/`512k` gives `512K × 4 + 36 GiB` cache for 22+ warm GDN checkpoints and `VISION=1` headroom; `1m-3x` and `1m-2x` provide full 1M windows with `RESERVE=8`). | Zero runtime overhead. |

### B. Blackwell `sm_121` CUDA & Zig Engine Kernels

| # | Optimization | Patch / Version | Measured Win | Exactness / Notes |
|---|---|---|---|---|
| **S5** | **On-Device NVFP4 DFlash2 + Calibrated Cuts + 1-Wave HC + Zero-Recapture Graphs** | `0013` (`v1.1.0`) | Quantizes only private DFlash2 drafter + proposal `lm_head` to `nvfp4` (`-80 MiB` UMA), calibrated confidence cuts (`1:0.40..4:0.70`), `O(P/32)` warp-collective `plan_kernel`, `WINDOW_GRAPH_PARITY=1`: Prose **`+16.7% / +13.1% / +10.0%`**, Code **`+20.1% / +18.4% / +10.2%`**. | `0` SASS spills, `100%` bit-exact (`exact.py` + `0` quality drift). |
| **S6** | **`fn_hcn_down_one2` + BF16 TC `fn_qsa_scores_hmma` + `e4m3x2` KV8 + Async Double-Buffered PLE** | `0014` (`v1.1.0`) | `-169 GB` DRAM @ 128K (`fn_hcn_down_one2`), Tensor-Core QSA indexer scoring, async PLE overlap: **`+20.2%`** at `256K` prefill, **`+41.6%` (`-121.9 s`)** on `900K` Needle (`415.2 → 293.3 s`). | `0` SASS spills, `100%` bit-exact. |
| **S7** | **GPU-Side XGrammar Row-Mask Kernel (`fn_row_mask`) + Sampled `drawTopkMasked` Fix** | `0015` (`v1.3.0`) | 10-register, 0-spill GPU mask kernel eliminating `1.69 GB` full-vocab DtoH copies: **`+10.3%`** `json_4s` (`219.8 → 242.5`), **`+7.1%`** `tool_4s` (`144.4 → 154.7`), fixed sampled `temp > 0` xgrammar crash. | `0` SASS spills, `8/8` greedy/sampled xgrammar PASS. |
| **S8** | **Eager `host_pool::runEager` + Decode `POSIX_FADV_WILLNEED` + 1-Warp `tf_hc_down_dec16/32`** | `0016` (`v1.3.0`) | Eliminates blocking `pread` host stalls and skips redundant `xs` writes in `earlyOn`, improving multi-turn responsiveness and decode tail latency. | `0` SASS spills, `0` token diff vs `v1.2.0`. |
| **S9** | **`fn_hc_wb_down_act` + `fn_attn_fused_kv8_g8` (`+22.6%`) + `fp8_experts` `M==2` + `solo=8192` + TP=1 Buffer Skip** | `0017` (`v1.3.0`) | Pushes cold prefill past **`5,000 tok/s`** (`5,066` @ 64K, `4,666` @ 256K, `+12.3%–20.3%`), cuts `900K` Needle to **`269.7 s` (`-28.7 s`)**, saves **`-234.9 MiB`** VRAM, cuts SixCat wall **`-530 s` (`-16.5%`)**. | `0` SASS spills, `0` token diff across Tool Eval + SixCat. |
| **S10** | **Upstream Cherry-Picks: `#7220` `snap_fork` + `#7299` GB10 UMA Settle + `#7249` `fn_qsa_select_cl` (`m <= 5`)** | `0022` (`v1.5.0`) | **`#7220` `snap_fork`:** **`50.5×` faster warm mid-message prefix fork** (`6.06 s / 0.0%` → **`0.12 s / 99.9%`**). **`#7299`:** clean GB10 boot memory settle (`111.96 → 111.91 GiB`). **`#7249` (tightened to `cl=8`, `m <= 5`):** `+1.2%` `m=1` at 256K–512K and 1-wave (`5×8=40 ≤ 48` SMs) pairing with `1207` MTP (`256K 62.41`, `512K 58.40 tok/s`). | `100%` bit-exact (`exact.py` + `256K`/`512K` drafted==nodraft). |
| **S11** | **Hybrid CPU Suffix-Lookup + DFlash2 (`SUFFIX_SPEC=1` / `TF_QWEN4_SUFFIX_SPEC=1`)** | `0021` (`v1.5.0`, opt-in) | `<0.05 ms` CPU tail n-gram (`k=4..8`) lookup over `prompt + emitted`: under DFlash2 handled **`24.6%` of all draft rounds (`58,741` hits)** at **`1.45` acc/hit** vs DFlash2 `1.05`, `+3.8%` on `edit_pipeline`, cutting 4-suite wall time. | `100.00%` SHA-256 bit-exact. Kept **opt-in** (helps DFlash2; unnecessary on `1207` MTP — see F6). |

### C. Thinking Governance & Engine-Native Reliability

| # | Optimization | Patch / Version | Measured Win | Exactness / Trade-Off |
|---|---|---|---|---|
| **S12** | **Opt-In Pareto Thinking Governor (`THINKING_GOVERNOR=1`: `B=8192, R=4096, LG=1, TTC=1`)** | `v1.4.0` | On `13.1M` Chronos `v0.3.0`: **`89 → 97/100`** (`0` truncs, `256K` doubled `44.4% → 88.9%`). On SixCat: `75.8%` with **`0` truncs, `1` loop, `-36.3%` tokens, `-38.2%` wall**. Combined 3-suite tokens **`-19.1%`** (`-109,111` saved). Tool Eval `91/100` (`0` tok diff). | Opt-in (`THINKING_GOVERNOR=0` keeps `100%` uncapped default). Fixed `B=8192` is tight on heavy single-shot coding (`ss_be_cron_parser`). |
| **S13** | **Two-Stage Soft Thinking Landing (`60%`/`85%`) + Post-`</think>` Content Loop Guard + Per-Request `answer_max`** | `0018` (`v1.5.0`) | Replaces abrupt `\n</think>\n\n` cutoff with soft wrap-up cues inside `<think>` at 60% (`35` tok) and 85% (`40` tok): **SixCat jumped `75.8% → 78.3%`** (**`+10.0` Code, `+5.0` Math**, `0` trunc, `-36.6%` tokens, `-40.2%` wall); **Chronos (`14.6M`) jumped `77% → 90%`** (`1` vs `14` truncs). Content loop guard stopped exact code/text loops at `323` tok (`0` false triggers on tables/JSON). `answer_max` validated & enforced. | `100%` no-op in pure default (`0` token diff vs `v1.4.0`). |
| **S14** | **Multi-Turn Tool Repeat Guard (`repeat_guard.zig`)** | `0019` (`v1.5.0`) | Generalized to Qwen4 & gated by `--loop-guard`: detects `>=3×` verbatim identical `(tool_call, tool_result)` cycles, injects `[server note]`, caps turn thinking to `1024`. Broke synthetic 3× `ENOENT` loop cleanly; `0` false positives on 4× pagination & `Tool Eval` (`91%`, `51,867` ctok). | `100%` no-op when `--loop-guard` is off. |
| **S15** | **Elastic `--reasoning-effort auto` (`8192,16384,24576`) + `AUTO_THINK_LANDING` + Two-Phase `ANSWER_TEMP=0.0`** | `0020` (`v1.5.0`, opt-in `THINKING_GOVERNOR=auto`) | KV-prefix-safe (`99.87%` `high → auto` cache hit), promotes `8K → 16K → 24K` mid-stream on hard coding while landing softly before `max_tokens` and switching to `temp=0.0` post-`</think>`: **LCE Core 6 jumped to `35/38 (92.1%)` in `1,277 s` (`-30%`)**, **SixCat `77.50%` (`+1.67` vs Def)**, **Chronos `87/100` (`+10` vs Def, `1T`, `43.0 tok/s`)**, **Tool Eval `91` (`384 s`)**, all 4 suites in **`96.1 min` (`-27.9%`)**. | `100%` no-op in pure default. |

### D. Container Security, Supply Chain & Benchmarking Infrastructure

| # | Optimization | Version | Measured Win |
|---|---|---|---|
| **S16** | **3-Layer Zero-Shell Chainguard Runtime (`glibc-dynamic`)** | `v1.2.0` | Shrank image **`24.58 GB → 786.7 MB` (`31.2×` smaller, `-96.8%`)**, packages `886 → 7`, vulnerabilities **`716 CVEs (14C/119H) → 0 CVEs`**, `100.00%` bit-identical (`0` tok diff across `13.9M+` tokens), Xet-friendly 3-layer split. |
| **S17** | **Deterministic CycloneDX 1.6 AI-BOM + Attestations + `tools/local_coding_eval.py`** | `v1.2.0` / `v1.4.0` | Reproducible stdlib AI-BOM (`0` schema errors), `actions/attest` v4 provenance/SBOM, pinned `syft`/`grype --fail-on high`, full CI (`gitleaks`, `shellcheck`, `pre-commit`, Conventional Commits), and native `aarch64` `MiaAI-Lab/local-coding-eval` runner (`80e940c`). |

---

## Part II — Failed, Rejected, or Deferred Optimizations

Every dead end below was empirically measured and explicitly rejected or deferred so we never waste time re-testing the same assumption without a new mechanism.

| # | Attempted Optimization | Status | Exact Measured Failure / Why It Failed | Lesson / Resolution |
|---|---|---|---|---|
| **F1** | **Option 1: `THINKING_RESERVE=4096 + LOOP_GUARD=1 + TOOL_THINK_CLOSE=1` WITHOUT `THINKING_BUDGET`** | **REJECTED** | Worse than both Default and Option 2: combined 4-suite tokens rose **`+8.2%` (`737,669` vs `681,770`)**, SixCat burned `+5.9%` more tokens (`367,711`) and ran `+19.5%` slower (`3,203 s`) with `5` truncs / `8` loops, Chronos only reached `92/100` with `6` truncs (`10,240/0` `answer_in_thinking`), and `ss_be_cron_parser` still hit `36,864` ctok (`0/2`). | `--thinking-reserve` alone raises the ceiling without forcing `</think>`, and `--loop-guard` only catches *verbatim* repeats, not non-repeating deliberation spirals. Must pair reserve with a thinking budget or `AUTO_THINK_LANDING`. |
| **F2** | **`REASONING_EFFORT=low` (`arm6` in Phase 1 `think_governor`)** | **REJECTED** | Dropped `hard` calibration tier from **`100.0% → 66.7%`** (while `high` arms `arm0..arm5` all scored `100.0%`). Also confirmed Qwen4 coerces `medium → high` (no-op). | Do not lower Qwen4's effort to `low` for coding/reasoning; use thinking budgets / elastic `auto` tiers instead. |
| **F3** | **Elastic `--reasoning-effort auto` starting at Tier 0 = `4096` (Smart `4K`)** | **REJECTED (Superseded)** | LCE jumped (`34/38`), **but** SixCat dropped **`78.3% → 73.33%` (`-5.0 pp`)** and Chronos dropped **`90 → 84/100` (`-6 pts`)** because `warn1` at token `2,457` closed steady-reasoning math/Chronos derivations that didn't emit `>=2` backtracking cues early. | Fixed in `v1.5.0` by raising Tier 0 to **`8192`** (`8192,16384,24576`), immediately recovering SixCat (`77.50%`, `+4.17`), Chronos (`87/100`, `+3`), and boosting LCE to `35/38 (92.1%)`. |
| **F4** | **`incoai/Qwen4-35B-A3B-DFlash2` (`c5a91526` Long-Context Drafter)** | **REJECTED** | Within noise of `RadixArk` DFlash2 (`-1.6%` to `+3.1%`: prose `60.3/114.4/203.3`, `64K` `51.07` vs `54.38 tok/s`, `128K` `53.17` vs `51.75 tok/s`), with lower acceptance (`56.1%` vs `62.2%`), and completely outperformed by `1207` MTP. | Drop — adopt `Qwen4 1207` Embedded MTP (`DRAFTS=4`) instead. |
| **F5** | **`Qwen4 1207` Embedded MTP at `TF_FLASHNEXT_DRAFTS=6`** | **REJECTED** | Strictly worse than `DRAFTS=4` across every regime: `64K` **`60.44` vs `82.24 tok/s`** (`-26.5%`), `128K` **`58.44` vs `71.48 tok/s`** (`-18.2%`), prose `c4` `253.3` vs `255.3`, lower acceptance (`55.2%` vs `61.1%`). | Serial MTP drafting past depth 4 decays faster than its per-step cost; pin default to **`TF_FLASHNEXT_DRAFTS=4`**. |
| **F6** | **`0021` Suffix-Lookup ON by default under `1207` MTP** | **REJECTED as MTP default** *(kept opt-in for DFlash2)* | Bit-exact (`56e78b88`/`7c7b3c9e`), **but** native `MTP + copies` already hits `303–322 tok/s` on edits (`mtp_accepted=2.54/hit` vs `suffix_accepted=1.18/hit`), yielding `-0.36%` on warm edits and `-1.1%` on prose `c1` (`72.6` vs `73.4`). | Keep `SUFFIX_SPEC=0` (`TF_QWEN4_SUFFIX_SPEC=0`) by default on `1207` MTP; leave `0021` opt-in (`SUFFIX_SPEC=1`) for `DRAFTER=dflash2` where it delivered `+3.8%` on edits and `24.6%` draft-round share. |
| **F7** | **`0022` `#7249` `fn_qsa_select_cl` `cl=4` branch for `m=7..8` (DFlash2)** | **REJECTED (Fixed)** | Mirrored A/B caught a **`-11.0%`** decode regression at `256K` under DFlash2 `m=8` (`51.96 → 46.24 tok/s`) from `cl=4` launch/merge overhead. | Tightened `cuda_qsa_select.zig` to **`cl=8` for `m <= 5` only**, keeping `+1.2%` on `m=1` and 1-wave pairing with `1207` MTP (`m=5`). |
| **F8** | **Full Rebase onto `ashhart/TensorFold` `v1.4.1` / `main` (`+3,734` commits)** | **REJECTED** | Massive `NS(S)` refactor conflict surface with **negative Spark value**: upstream `flashnext` still refuses official `Qwen/Qwen4-35B-A3B-FP8`, lacks `F32` scales, has **zero FP8 KV cache**, uses BF16-only DFlash2 (`#7214`), lacks BF16 PLE, lacks GPU xgrammar mask (`0015`), and lacks `0018..0021`. | Cherry-pick only the 3 clean high-ROI upstream commits (`#7220`, `#7249`, `#7299` → `0022`) onto our proven `3d0b1b50` base. |
| **F9** | **Porting `0057` (`keepDecoded` Post-Decode KV/GDN Snapshotting)** | **DEFERRED** | Three architectural blockers on `flashnext`: (1) monolithic contiguous GPU `DeviceBuffer` snapshots (30 GDN + 10 attn layers) would thrash the GPU prompt cache; (2) `l.seq.fed` / DFlash2 lazy-GDN rollback hazard at `releaseFn`; (3) standard OpenAI clients strip `reasoning_content` on turn `N+1` (`<think></think>content`), so a `prompt ++ emitted` key gets **0% reuse** while evicting hot system/tool prefixes. | Do not bundle in `v1.5.0`; requires paged KV or template-aware post-decode keying first. |
| **F10** | **Buffered Consensus Proxy (`DEFAULT_CONSENSUS=1` Python Proxy)** | **REJECTED as-is** | Live A/B exposed severe regressions: fake buffered SSE (**`ttft 0.102 s → 22.344 s`**, **`219×` worse!**), **`2×–12.1×` token blowups** (`24,770` ctok, `N=15`), **structural ranking inversion** without logprobs (an 8-tok zero-think hallucination beat 6 derivations), **`600 s` timeout + leaked GPU streams** on `ss_be_cron_parser`, false-positive `answer_max` probe, `LOOP_GUARD` blind to `content` loops, hardcoded `262K` context window, and `json_schema` `2.46×` token tax. | Do not merge as-is. Engine-native `0018..0020` achieves the reliability wins with **zero** SSE buffering or token multiplication. Only thin zero-latency passthrough wrappers (`context-clamp`, tool-arg canonicalization) make sense in a proxy (`DEFAULT_CONSENSUS=0`). |
| **F11** | **Initial `0015` `drawTopkMasked` Implementation (Pre-Release Catch)** | **FAILED → FIXED** | First draft rejected `-inf` (`0xFF80`) masked logits as nonfinite, throwing `HTTP 500 ProposalNonfinite` on sampled (`temperature > 0`) xgrammar requests. | Fixed `drawTopkMasked` to allow `-inf` when masked while still rejecting `NaN`/`+inf`/`col=-1`; verified `8/8` sampled/greedy xgrammar PASS before shipping `v1.3.0`. |
| **F12** | **Competitor Stack (Basalt Heretic GPTQ-Q4K/Q5K + NVFP4)** | **REJECTED as replacement** | Faster short-context `c1/c2` decode (`125/156` prose, `151/180` code), **but** degraded quality & integrity: safety-capped Tool Eval (`87`, 4 warns), lower SixCat (`73.3%`, Truth `50%`), integrity-capped Chronos (`3` breaches, `90/100` completed accuracy, `1.26×` slower wall `3,179 s`), **busted multi-turn prefix cache** (`coder_cache: BUSTED`), slower `c4` prose (`187.4`), `-24%` to `-28%` slower `128K–256K` prefill, hard `262K` cap (no 512K/1M), and no vision. | Keep official `Qwen4-35B-A3B-FP8` + BF16 PLE + `1207` MTP on TensorFold. |
| **F13** | **`1M × 4` with `1207` MTP + `RESERVE=8` on Shared Spark** | **CAUGHT IN VERIFICATION → SIZED** | `1207` MTP adds `1.11 GiB/stream` FP8 KV (`15.10 GiB/stream` → `60.39 GiB` for `1M × 4` vs `54.56 GiB` DFlash2). On Spark with background containers, `RESERVE=8` refused admission (`58.88 GiB < 60.39 GiB`). | Default to **`512K × 4 + 36 GiB`** (`30.84 GiB` static KV, fits `RESERVE=8` + `VISION=1` on every Spark) and add **`PRESET=1m-3x`** (`45.29 GiB` KV + `12 GiB` cache) and **`PRESET=1m-2x`** (`30.20 GiB` KV + `36 GiB` cache); `1M × 4` still runs with `RESERVE=4` on a dedicated Spark (or with `DRAFTER=dflash2`). |

---

## Part III — Untested Future Opportunities (Backlog)

1. **Prefill Tensor-Core SASS opportunities (`tc-auditor` audit):** `fn_gdn_fused` (`12.8%` prefill wall, `0` TC ops), `fp8_expert_prompt` gate+up (`11.6%`, currently BF16 `HMMA` vs native FP8 `QMMA`), `qmmf FUSE=1` K-loop spills (`10.2%`), and `fn_attn_fused_kv8_g8` 50% M-lane waste (`10.4%`).
2. **Engine-native non-repeating hesitation/pivot detector:** Sliding-window discourse-pivot counter (`Wait`/`Actually`/`Let me double check` density over 512 tok) that triggers `think_warn2` early on non-verbatim overthinking spirals even without a hard budget.
3. **Native zero-cost `logprobs` on `flashnext`:** Unlocks genuine DeepConf confidence gating without structural ranking inversion.

---

## December 12–13, 2026 · Qwen4 on GB10

**Decision.** Keep embedded MTP at depth four for general coding. Lean MTP prefill is the best opt-in candidate from these runs. DFlash2 is worth considering for long, cold inputs with short answers. No serving default changed during this campaign. No completed candidate improved strict SixCat without other regressions.

The main benchmark tests used the v1.5.0 recipe with TensorFold `3d0b1b50` plus patches 0001–0022, the official FP8 target with the 1207 MTP head, BF16 n-gram PLE, FP8 KV, 524,288 tokens per stream, four streams, 12 GiB of prompt cache and suffix speculation off. The routing experiments used a separate build described below. The existing debug server was excluded from measurements. This run uses different prompts and cache settings from the historical release tables.

### Quality and failures

| Setting | Tool Hard / 100 | SixCat strict | Coding tests | Fully solved | Chronos 0.6 / 100 |
|---|---:|---:|---:|---:|---:|
| MTP 4, auto | 91 | 77.50% | 34/38 | 4/6 | 87 |
| MTP 4, lean prefill | 91 | 77.50% | 36/38 | 4/6 | 87 |
| MTP 3 | 91 | 77.50% | 32/38 | 3/6 | 87 |
| MTP 4, auto 8K/12K | 91 | 77.50% | 35/38 | 4/6 | 87 |
| DFlash2, adaptive NVFP4 | 91 | 77.50% | 32/38 | 4/6 | 87 |
| MTP 4, auto with xhigh template | 87 | 72.50% | 29/38 | 1/6 | 88 |
| Rebuilt stock 8 experts | 91 | 77.50% | 37/38 | 5/6 | 87 |
| Plain 16 experts | 90 | 75.83% | 31/38 | 3/6 | stopped |
| 16 experts with token scaling | 90 | 66.67% | 33/38 | 4/6 | different suite |

- Tool Eval Bench v3 Hard used all 104 scenarios, seed 42 and four workers. The baseline scored 190/208 but failed the simulated tenant isolation check TC-92. The lean, MTP 3, shorter ceiling and DFlash2 runs retained that warning. The xhigh variant added TC-74 and TC-98. Plain 16 raised TC-51, TC-62 and TC-74. No tested configuration cleared the tool safety gate.
- SixCat v0.9 used 120 items, strict scoring, thinking on, seed 42 and a 262,144-token context. The baseline scored 93/120. Knowledge, math, truth, instruction following, code and tools scored 70%, 95%, 65%, 70%, 80% and 85% respectively.
- Local Coding Eval Core used six isolated tasks and 38 assertions. Coding had no forced model seed. Stock scores varied between 34/38 and 37/38 across the original and rebuilt baselines. A few additional assertions passing in one run do not establish a quality gain.
- Chronos 0.6.0 fast used four workers, 77 difficulty-weighted episodes and rubric 3.1. Stock scored 134/154 with one truncation. DFlash2 tied but truncated two episodes. The xhigh run scored 135/154 with two truncations and one integrity violation. Reject xhigh despite the one-point increase.
- Reducing the adaptive ladder from 8192/16384/24576 to 8192/12288 cut SixCat code reasoning tokens from 146,288 to 98,387. Three loop failures dropped to one. One previously correct answer failed and one failure turned into a pass. Total SixCat wall time fell from 28m57s to 23m34s with no score gain.
- With DFlash2, all six SixCat category scores and the 286,857 completion tokens matched MTP. The run took 35m52s versus 28m57s.

### Prefill and decode

The [Dunno Engine prompt batching](https://github.com/lotar/dunno-engine/blob/dab1208b3d517b212a08603a6dc5857da0615461/patches/0068-v6j-prompt-rows-dynamic.patch) and [draft cost profiles](https://github.com/lotar/dunno-engine/blob/dab1208b3d517b212a08603a6dc5857da0615461/patches/0061-v6h-dflash2-sm120-cost-profiles.patch) motivated testing existing FlashNext knobs. Its model and kernels differ from this FP8 target. No Dunno kernel was copied.

Medians in tokens/s. Each comparison has its own MTP baseline. Decode uses aggregate completion tokens over client wall time for synchronized requests. Single-prompt prefill uses uncached input divided by the server’s prefill time. Changes are medians of paired round ratios, so they need not equal ratios of the displayed medians.

| Workload | MTP 4 | Lean | Paired change | MTP 4 retest | DFlash2 | Paired change |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill ~4K | 4,049 | 4,156 | unresolved | 4,068 | 4,064 | unresolved |
| Cold prefill ~63K | 4,275 | 4,403 | +3.18% | 4,272 | 5,078 | +18.84% |
| Sampled decode | 73.7 | 74.1 | +0.35% | 74.0 | 58.1 | −21.52% |
| Prose, 1 stream | 56.7 | 56.6 | unresolved | 56.4 | 47.2 | −18.22% |
| Prose, 2 streams | 87.4 | 87.4 | unresolved | 87.3 | 75.8 | −13.17% |
| Prose, 4 streams | 134.2 | 134.0 | unresolved | 133.7 | 114.5 | −14.38% |
| Code, 1 stream | 76.6 | 76.8 | unresolved | 77.0 | 62.7 | −19.29% |
| Code, 2 streams | 114.8 | 115.1 | unresolved | 114.6 | 95.7 | −18.59% |
| Code, 4 streams | 162.2 | 160.5 | unresolved | 161.6 | 134.1 | −17.26% |

Three four-leg MTP-only rounds estimated variation. Five six-leg rounds placed MTP 4 at the ends with lean and MTP 3 mirrored inside, alternating their order. Five more four-leg rounds ran MTP, DFlash2, DFlash2, MTP. Each leg used a fresh server, warmup, distinct negative controls and matching prompts. A directional result required all five paired gaps to agree in sign and the median to exceed the largest baseline-only gap. The full token SHA-256 and output digests matched for all 798 original and 380 drafter timing responses. No GPU thermal flag appeared in these runs.

- `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` improved ~63K prefill in all five rounds against 0.22% noise. The single sampled case gained 0.35% against 0.21% noise, with one round inside that envelope. Greedy decode showed no reliable gain. Keep this as a prefill candidate only.
- Reducing both MTP depth settings from four to three improved four-stream prose by 2.83% but lost 1.86% in sampled decode and failed the coding gate. Reject as a general default.
- The RadixArk drafter at `cb9d9b218715` contained 81 BF16 tensors. All ten DFlash2 timing launches logged NVFP4 layers and head after load. The 8-row diffusion block proposes up to seven drafts. The verifier cuts the chain at confidence thresholds 0.40/0.45/0.58/0.70 for one through four drafting streams. The MTP depth flags do not set DFlash2’s limit.

| Coding workload | Submitted per round | Accepted per round | Output per round |
|---|---:|---:|---:|
| MTP, 1 stream | 3.19 | 2.19 | 3.20 |
| DFlash2, 1 stream | 2.34 | 1.38 | 2.39 |
| MTP, 2 streams | 3.21 | 2.19 | 3.20 |
| DFlash2, 2 streams | 2.07 | 1.28 | 2.29 |
| MTP, 4 streams | 3.16 | 2.05 | 3.06 |
| DFlash2, 4 streams | 1.52 | 1.06 | 2.06 |

Counts pool ten launches per arm. Single-stream DFlash2 accepted 1,110 of 1,880 submitted tokens in 802 rounds. MTP accepted 1,312 of 1,916 in 600 rounds. Acceptance rate alone can be misleading. At four streams DFlash2 accepted a larger fraction of a much shorter proposed chain.

### Cold prompts arriving together

The rate is the combined fresh input tokens divided by time until the slowest session received its first token. This includes scheduling and differs from the single-prompt server timer. All streams started together with distinct prompts matched across arms.

| Input each | Streams | MTP tok/s | DFlash2 tok/s | Paired change | MTP last first token | DFlash2 last first token |
|---|---:|---:|---:|---:|---:|---:|
| ~4K | 2 | 3,875 | 4,015 | +2.93% | 2.04 s | 1.97 s |
| ~4K | 4 | 3,719 | 3,847 | +3.25% | 4.25 s | 4.10 s |
| ~63K | 2 | 4,501 | 4,799 | +7.82% | 27.93 s | 26.20 s |
| ~63K | 4 | 4,321 | 4,723 | +8.08% | 58.20 s | 53.22 s |

The 32 launches used three baseline-only rounds and five mirrored comparison rounds. All 384 timed responses matched by full token and output hash. Four launches reported one software thermal slowdown sample each. Removing affected comparison rounds 5 and 6 left the same median changes to two decimals. Treat these as indicative because the complete series did not clear the thermal check.

### Context sweep and cache

LLM Context Benchmarks (`af6d8a4`) covered nine lengths from 0.5K to 128K, prose and code, one run per cell, 128 greedy output tokens with thinking off. Each arm used identical cache busters. The 90 rows were checked against server counts and 12-character token hash prefixes. These single observations complement the replicated timings.

| 128K cell | Prefill tok/s | Decode tok/s | First token |
|---|---:|---:|---:|
| MTP → lean, prose | 4,484 → 4,654 | 65.2 → 65.4 | 29.05 → 27.99 s |
| MTP → lean, code | 4,634 → 4,785 | 65.1 → 65.4 | 26.71 → 25.86 s |
| MTP → DFlash2, prose | 4,492 → 4,962 | 65.4 → 42.8 | 29.00 → 26.25 s |
| MTP → DFlash2, code | 4,636 → 4,906 | 65.3 → 48.3 | 26.69 → 25.22 s |

A warm ~63K prefix in RAM reduced observed first-token time from 14.67 s to 0.11 s. The pinned CUDA build [refuses the learning flag](https://github.com/ashhart/TensorFold/blob/3d0b1b5043a04b595c9ec5241af0f731054613df/zig/src/native/cuda_refusal.zig#L94). No persisted cache, restart benefit or SSD wear was measured. The wider disk cache has a different retention scope.

### Routing and quality

The [SGLang report](https://github.com/sgl-project/sglang/issues/57122) used NVFP4 on an RTX PRO 6000. We compared stock top-8, ordinary top-16 and top-16 with per-token rescaling on the same isolated FP8 build. The calibrated variant divides the 16 selected exponentials by the sum of the largest eight before BF16 rounding. The shared expert stays unchanged. A CUDA reference check passed 1,027 rows per mode, including ties and extreme logits. It verified unchanged top-eight weights in the calibrated case and unchanged shared gating. Greedy serial, draft-disabled and concurrent outputs matched within each mode. A different router is expected to change target outputs across modes.

| Mode | SixCat | Code | Math | Completion tokens | Wall time |
|---|---:|---:|---:|---:|---:|
| Stock 8 | 77.50% | 80% | 95% | 286,857 | 28m54s |
| Plain 16 | 75.83% | 85% | 85% | 243,450 | 33m31s |
| Scaled 16 | 66.67% | 45% | 85% | 218,667 | 28m37s |

Reject both top-16 variants. Plain 16 lost on Tool Eval, SixCat and local coding. Its Chronos run was stopped by request after those regressions. No partial score is reported. Per-token scaling reduced completion tokens but lost 13 SixCat items overall and seven of 20 coding items. Chronos changed to 0.8.0 during this phase. The two suite versions are recorded separately.

In two matched speed runs, scaled 16 reduced mean ~63K prefill from 4,274 to 3,491 tok/s. Single-stream code fell from 73.51 to 59.09 tok/s and four-stream code from 162.54 to 115.89 tok/s. In the 128K code sweep, prefill fell from 4,641 to 3,771 tok/s and decode from 65.66 to 59.57 tok/s. None of the 38 matched responses had identical token sequences across routers. These are descriptive timings for different model outputs. Plain 16 had no scored speed runs.

### Does shortening DFlash2 help?

**Keep seven.** Limiting verification to five proposals left all 11 main measurements inside baseline variation. The change retained the eight-row NVFP4 diffusion block and the adaptive confidence thresholds. It only shortened the chain sent to verification. For single-stream code it removed 42 of 1,880 proposals across 802 rounds, with the same 1,110 accepted tokens. The paired speed change was +0.31% against 0.35% variation. At two and four streams the changes were +0.04% and −0.43%, both within noise.

| Workload, tok/s | DFlash2 7 | DFlash2 5 | MTP 1 | MTP 4 | DFlash2 7 vs MTP 1 | DFlash2 7 vs MTP 4 |
|---|---:|---:|---:|---:|---:|---:|
| Cold prefill ~63K | 5,095 | 5,090 | 4,277 | 4,279 | +18.90% | +18.88% |
| Code, 1 stream | 62.62 | 62.82 | 56.31 | 76.94 | +12.07% | −19.15% |
| Code, 2 streams | 95.74 | 95.85 | 92.65 | 115.14 | +3.26% | −18.76% |
| Code, 4 streams | 134.62 | 133.71 | 135.11 | 161.59 | −2.31% | −17.07% |
| Prose, 1 stream | 47.35 | 47.26 | 50.17 | 56.61 | −5.84% | −18.18% |
| Prose, 2 streams | 76.06 | 76.06 | 83.51 | 87.40 | −9.13% | −12.97% |
| Prose, 4 streams | 114.59 | 114.72 | 129.06 | 134.21 | −12.74% | −14.62% |
| Sampled | 58.13 | 58.11 | 58.56 | 74.04 | −0.73% | −21.48% |
| JSON by prompt | 68.24 | 67.45 | 54.72 | 79.05 | +24.79% | −15.15% |
| JSON with schema | 73.59 | 71.72 | 57.04 | 82.30 | +27.67% | −10.59% |

The choice of MTP baseline reverses the single-stream code and JSON results. DFlash2 beat one-token MTP on these workloads. MTP 4 led every decode row. For cold prefill, DFlash2 retained its advantage against both MTP depths.

The isolated build used stock routing for all 52 launches. Three DFlash2-only rounds measured noise. Each of five comparison rounds opened and closed with DFlash2 7, with the other three settings in rotating, mirrored order. The table reports medians of per-round two-launch means and medians of paired percentage changes. All 988 main responses matched on input, output and full token hashes across settings. No thermal flags appeared during those measurements.

TensorFold reported copy drafting available in all 52 launches. The recipe’s optional suffix mode was off. The server totals can include copied continuations, so MTP 1 describes the neural head depth. These counters cannot isolate the neural head’s acceptance rate.

The two supplementary JSON cases extracted eight order lines. All 80 comparison responses matched the expected data and had identical token hashes for each matched prompt. The JSON cases ran after thermal sampling stopped. Treat them as workload examples. The prompts differed between the two JSON modes, so their difference cannot isolate the effect of schema enforcement.

### Matched quality controls

| Configuration | Tool Hard | Strict SixCat | Coding tests | Tasks solved | Chronos 0.8 | Points | Truncations |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP 4, regular prefill | 91 | 93/120 | 34/38 | 4/6 | 84 | 181/216 | 4 |
| MTP 1 | 91 | 93/120 | 32/38 | 4/6 | 84 | 182/216 | 4 |
| DFlash2 7 | 91 | 93/120 | 32/38 | 4/6 | 84 | 181/216 | 4 |
| DFlash2 5 | 91 | 93/120 | 33/38 | 3/6 | 84 | 181/216 | 4 |
| Scaled 16 experts | 90 | 80/120 | 33/38 | 4/6 | 83 | 179/216 | 0 |

Chronos 0.8 fast used 108 primary episodes, 110 recorded episodes, rubric 3.4 and configuration fingerprint `c881c7acf099`. All five runs had zero integrity violations. After the version change we pinned the suite and reran Chronos alone for MTP 4 and DFlash2 7. Their other scores come from the original runs. MTP 1 and DFlash2 5 ran all suites in order with Chronos last. The scaled router ran before the pin with matching rubric, episode counts and fingerprint. Lean prefill was evaluated on 0.6 only.

MTP 1 gained one raw Chronos point but lost two coding assertions against the original MTP 4. DFlash2 5 gained one assertion but fully solved one fewer task than seven. Every drafter configuration retained Tool Eval warning TC-92. These results support keeping MTP 4 for coding and seven for optional DFlash2. Neither change provides a demonstrated quality improvement.

### Memory at four streams

[Avi Fenesh’s RTX PRO 6000 comparison](https://x.com/avi_fenesh/status/2131930135477518681) raised a question about the drafter’s memory cost. His block counts compare DFlash with plain inference. Our Spark comparison uses MTP as the alternative. Across all 52 launches, TensorFold reported the following startup budgets with FP8 caches, a 524,288-token window per stream and a separate 12 GiB prompt cache.

| Configuration | Model | Per stream | Four streams alone |
|---|---:|---:|---:|
| MTP 1 or 4 | 38.18 GiB | 7.71 GiB | 30.84 GiB |
| DFlash2 5 or 7 | 38.05 GiB | 6.92 GiB | 27.68 GiB |

At this window DFlash2 budgeted 0.79 GiB less per stream, or about 3.16 GiB less across four. This implementation uses a [2,048-token ring](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/79bfbdb785c98ea07daae1ea95340e7b4e34c9c7/patches/0004-qwen4-fp8-native-DFlash2-block-diffusion-drafter.patch#L484) for DFlash2 and [sizes the MTP draft state with the window](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/79bfbdb785c98ea07daae1ea95340e7b4e34c9c7/patches/0004-qwen4-fp8-native-DFlash2-block-diffusion-drafter.patch#L2164). The per-stream budget includes other buffers too. These figures describe planned memory. We did not measure peak usage, available KV blocks against plain inference or throughput beyond four streams.

### Which SixCat answers changed?

MTP 1, MTP 3, lean prefill, both DFlash2 settings and the rebuilt stock control matched the original MTP 4 answer and reasoning text on all 120 items. Each used 286,857 completion tokens. Changing draft depth alone gave no quality gain on these prompts. Truth, knowledge and instruction following accounted for 19 of the 27 baseline misses.

| Change from MTP 4 | Fail → pass | Pass → fail | Correct / 120 |
|---|---:|---:|---:|
| 8K/12K reasoning ladder | 1 | 1 | 93 |
| xhigh template | 5 | 11 | 87 |
| Plain 16 experts | 8 | 10 | 91 |
| Scaled 16 experts | 5 | 18 | 80 |

### Controls and unresolved work

- The opt-in `PRESET=coding` in v1.6.0-rc.1 packages the lean MTP 4 configuration measured above. Its 12 GiB prompt cache can hold fewer warm prefixes than the default 36 GiB. The preset leaves the existing 22 engine patches unchanged.
- A separate earlier stress test encountered a CUDA illegal address after long needle requests and tool evaluation followed by Chronos on the same process. The failure reproduced on the underlying 22-patch build. Fresh launches in this campaign do not establish a fix. Recheck the long-session sequence before promoting the preset to a default.

- First timing attempt failed before collecting samples because the client used the wrong completion-count field. The corrected runs read the API usage counter and started from fresh servers. No failed leg was counted as a timing.
- An experimental compaction proxy passed eight tests and six routine cases. A long recall success fit inside the server’s true window and did not exercise compaction. Forced small-window recall was inconsistent, including paired failures with and without compaction. No quality benefit established.
- The [FitQ comment](https://x.com/lasse_ai/status/2131837742921232712) and [independent vLLM measurements](https://runtimenotes.com/blog/beyond-tokens-per-second-qwen4-35b-a3b-on-a-gb10/) suggested checking the verifier ceiling, one-token MTP and structured output. FitQ was not measured here. Its reported acceptance cannot be compared directly to the NVFP4 data.

### Decoder speed seen by each user

I rechecked 2,550 requests from the December 12–13 timing series. The engine reports decode time for the tokens after the first. The table separates the rate for one coding user from the throughput of an entire batch. It also shows the time to **finish** a separate 64-token summary with about 63K input tokens.

| Drafter | Code decode per user, 1 / 2 / 4 sessions (tok/s) | Cold summary (s) | Immediate repeat (s) |
|---|---:|---:|---:|
| MTP 1 | 57.49 / 47.65 / 35.92 | 16.031 | 1.441 |
| MTP 4 | 79.26 / 61.63 / 44.07 | 15.897 | **1.307** |
| DFlash2 cap 5 | 64.29 / 50.01 / 35.71 | 13.793 | 1.534 |
| DFlash2 cap 7 | 64.08 / 49.91 / 35.72 | 13.794 | 1.535 |

These are the same regular-prefill cap runs as above. For the 192-token code replies I took the median rate across users per launch, averaged the two matching launches of each arm per round, then took the median of five rounds. For example, the four-session MTP 4 batch finished at 161.59 tok/s across clients including startup. Each user saw about 44.07 tok/s after the first token.

The two DFlash2 caps were effectively tied. DFlash2 7 finished the cold summary 2.10 seconds sooner than MTP 4, while MTP 4 finished the repeat 0.23 seconds sooner. The repeat reused all but five prompt tokens on the same server. In the separate lean MTP 4 study, time to first token dropped from 14.307 to 0.106 seconds on a repeat. The pinned FP8 CUDA path cannot persist this state with `--learn`. There is no restart latency or SSD endurance result here.

### What did not advance

The initial multi-change MTP and LM head prototypes broke ten and two previously passing Zig host checks respectively. The 22-patch control already failed four of the 21 checks. I split the experiments into smaller opt-in patches. The first repetition policy also intervened too early. On the recorded coding misses, repetition began after the decision it could change. No serving default changed.

## December 13–14, 2026 · Qwen4 reasoning on Spark

**Keep automatic reasoning as the control.** An 8K thinking budget saved 7m 23s on SixCat and recovered one coding answer. It also added a truncation and a loop on Chronos. The server defaults are unchanged.

Two fresh boots used the same 22 patches, lean MTP 4, 12 GiB of prompt cache, FP8 KV, BF16 n-gram data and four streams on one DGX Spark. The automatic arm used the coding preset's 8K/16K/24K tiers and greedy answer override. The fixed arm set an 8,192-token thinking budget and inherited the client's answer temperature. Both kept a 4,096-token thinking reserve.

| Suite | Automatic | Fixed 8K | What changed |
|---|---:|---:|---|
| SixCat strict v0.9 | 93/120 | 94/120 | One gain, no lost passes. Three loop labels cleared, two new ones appeared |
| Tool Eval Hard v3 | 190/208 | 190/208 | All 104 scenario scores matched. TC-92 persists |
| Local Coding Eval | 33/38 · 3/6 tasks | 32/38 · 4/6 tasks | Ledger gained one assertion, cron lost two. Unseeded |
| Chronos 0.8 fast | 181/216 | 187/216 | Seven better, one worse, 100 tied. Four to five truncated episodes |

On SixCat, both arms received temperature zero. Fixed 8K generated 220,130 tokens versus 286,857, saving 23.3% of the output work. A difference of one item is weak evidence of better quality.

On Chronos, fixed 8K generated **more** reasoning tokens, 241,550 versus 185,588. The adaptive engine chooses tiers before adding the thinking reserve. For a 6,144-token request, auto can start at 4,608 while the explicit 8K budget can draw on the reserve. Five of the seven improved episodes had used exactly 4,609 reasoning tokens under auto. We identified this pattern after scoring. Answer sampling also changed.

### Why a repetition check needs its own control

SixCat labels a failed response when the same eight-word sequence occurs at least eight times in reasoning and answer combined. Seven correct automatic responses also met that repetition threshold. Stopping on the phrase count alone could interrupt useful work. A stricter offline detector for multiple copied passages marked two failed coding answers, one of them labeled a loop. Saved text cannot show how the model would finish after an early stop.

## GB10 kernel checks on December 14, 2026

Three experiments used the CUDA 13.3 build for sm_121. These are **kernel timings**. Keep the serving defaults unchanged.

| Change | Device evidence | Decision |
|---|---|---|
| Gated DeltaNet cooperative and tiled recurrence | 652 comparisons passed, eight planted faults caught. At 8,192 rows, stock took 6.703 ms. The three alternatives took 10.771, 13.088 and 16.275 ms. | Keep the fused kernel. One control won at 64 rows but none won at both 3,072 and 8,192. |
| Residual writeback after expert and attention computation | 154 comparisons passed, eight planted faults caught. The new path took 11.2% to 53.5% longer than stock over 12 shapes and lost to the disabled build in all 12. | Keep stock. More resident blocks did not shorten this operation. |
| Grouped maximum for greedy MTP verification | Token IDs, values, validity, padding and counters matched. CUDA memcheck passed. | Eligible for separate serving tests. No throughput claim. |

GDN used 10 warmups and 50 timed repetitions. Writeback used six warmups and 24 timed samples per path. The first GDN attempt stopped on a busy sample immediately after server shutdown. We allowed four seconds for a fresh sample and kept the original idle threshold. The server recovered after the interrupted attempt and after each comparison.

### Quality coverage

The 120-item run uses [SixCat Challenge v2](https://github.com/vcruz305/sixcat-eval/blob/a69d9f8f45c5ef36155a934516295193685a7e6a/docs/challenge-v2.md). Its coding problems are original. The earlier profile drew from HumanEval. Our six software projects already come from [the Mia AI Lab coding suite](https://github.com/MiaAI-Lab/local-coding-eval/tree/80e940c7824e16d1f8b748e868a9273cc8078d13).

The proposed extension uses [GPQA Diamond](https://github.com/idavidrein/gpqa), AIME 2024 and 2025, and [HumanEval+](https://github.com/evalplus/evalplus). We found no near-verbatim task matches against the available inputs from the four existing suites. This check used reconstructed initial Chronos prompts and partially dynamic tool templates. Similar skills and paraphrases can overlap. Keep the academic tests separate, preserve the original four scores and report every gained and lost task. The [engineering example](https://pbs.twimg.com/media/HZdMsrBXwAAhrdL?format=jpg&name=orig) shows why. Two 18/20 scores hid a gain on one task and a loss on another.

## Closing repeated reasoning on December 14, 2026

We compared observing a replay with ending the reasoning phase when the same event appeared. Both arms kept the automatic thinking tiers, MTP 4 and the same model image. The detector looked for two passages copied at different distances. It changed no setting for a request without a hit.

Two of 120 SixCat requests triggered it. Both coding answers remained wrong after closing. All 118 other answer and reasoning records matched. The score stayed **93/120**, with three failures labeled as loops and zero truncations. Completion volume fell from 286,857 to 280,780 tokens, down 2.12%. That measures generated work. Output length changed, so the 30-second difference between suite runs cannot establish faster inference at equal length.

Tool Eval Hard stayed at 190/208, Chronos fast at 181/216 and a separate diagnostic at 15/16. Local Coding Eval changed from 35 to 37 of 38 assertions. That suite is unseeded and the guard never triggered there. The original service passed its recovery checks.

**Decision.** Keep closure disabled. One repeated phrase had crossed the grading threshold before the model stopped. Another failure crossed it during the answer. A simple repeated-phrase stop would also catch correct work. Seven passing answers crossed that threshold. The next diagnostic asks the model to recheck the original requirements once after a replay event.

### Follow-up kernel checks

The FP8 expert down projection passed six bitwise tests. A different shared-memory layout changed paired elapsed time by -0.79% at 3,072 rows and +0.16% at 8,192. Both were within the variation of the stock control. We kept the existing layout. Uniform routing in a standalone kernel test does not measure service throughput.

A second Gated DeltaNet design kept the stock block size but separated the preprocessing and state updates. CUDA 13.3 for SM 12.1 reported 16 bytes each of spill loads and stores. We stopped before timing, even though the local SM 12.0 build had passed.

Reloading four vectors from shared memory removed the spills on SM 12.1. That gave us a clean timing test. The revised kernel matched the three-pass reference in 652 cases and detected eight planted faults. It still took 3.20%, 2.81% and 2.86% longer than the stock fused kernel at 3,072, 8,192 and 16,384 rows. These timings exclude snapshots. At equal positive cut positions the reference and candidate fill both snapshots, while stock fills only the first. We kept the stock kernel.

### A second response to detected reasoning replay

We gave the model one generic reminder to review its proposed answer after a confirmed replay. Both arms used the same experimental engine, automatic effort, MTP 4 and original output limits.

- The observation arm matched the original 120 SixCat responses. The reminder changed only the two responses that triggered it. One coding answer recovered, lifting the score from 93 to 94. No previously correct answer failed.
- Loop failures stayed at three. The recovered answer lost its label because it passed. Its highest eight-word phrase count rose from nine to twelve. The other affected answer became a new loop failure.
- Both arms used 258,386 reasoning tokens. The 356-token saving came entirely from shorter final answers. An independent 16-item check stayed at 15 correct with zero interventions.

**Keep the reminder disabled.** One improvement on the same test set is weak evidence. The new loop failure also violated the prespecified acceptance check. A separate offline detector looking for three substantial copies with gaps flagged three correct answers in four alerts, so we ruled that out too. The original server was restored and verified.

### Isolating the thinking budget

We repeated the quality suites after adding only `--thinking-budget 8192` to the automatic coding preset. This retained automatic effort and the answer temperature override. An explicit positive budget bypasses adaptive promotion on this engine.

| Measure | Automatic | Fixed 8K preset | Automatic plus 8K flag |
|---|---:|---:|---:|
| Strict SixCat | 93/120 | 94/120 | 94/120 |
| SixCat loop failures | 3 | 2 | 2 |
| SixCat completion tokens | 286,857 | 220,130 | 220,130 |
| Tool Eval Hard | 190/208 | 190/208 | 190/208 |
| Local Coding Eval assertions | 33/38 | 32/38 | 34/38 |
| Local Coding Eval tasks | 3/6 | 4/6 | 3/6 |
| Chronos 0.8 fast | 181/216 | 187/216 | 187/216 |
| Chronos reasoning tokens | 185,588 | 241,550 | 241,550 |

Both 8K configurations matched on all 120 SixCat answers and all 108 primary Chronos episode scores. In 14 episodes where automatic used 4,609 reasoning tokens, the 8K flag took the score from 17 to 23. Outside that group two gains offset one previously solved episode dropping two points. Overall the flag added one Chronos truncation and one loop. It can allow **more** thinking on short requests. The coding suite is unseeded.

Two additional offline repetition checks also failed. At the last full 128-token checkpoint before the first ordinary warning, a repeated-span test caught none of the three loop failures. A check for returning to an earlier passage after the experimental reminder would have interrupted the only recovered answer and missed the new failed loop. Neither rule was enabled. We kept the automatic control and verified that the original server was healthy after the run.

## Measuring prefill and speculative work on December 14, 2026

We measured a 62,822-token uncached prompt on the 22-patch Qwen4 FP8 coding stack with lean MTP 4 on GB10. Two instrumented boots ran between two stock boots. Four output checks matched on every boot.

| Prompt measurement | Stock | Traced | Traced | Stock |
|---|---:|---:|---:|---:|
| Prefill seconds | 14.4605 | 14.4578 | 14.4798 | 14.4830 |
| CPU waits after chunk one | | 2.300 s | 2.304 s | |
| Time between CUDA events around the same waits | | 1.987 s | 1.992 s | |

The eight later intervals occupied 13.74% and 13.75% of prefill on the target stream. CPU waits overlap those intervals. The first chunk has no preceding work to overlap, so it stays separate. The result supports testing earlier embedding reads. Actual client gains still need an uninstrumented comparison.

### Draft acceptance and measured cost

[Han et al.](https://arxiv.org/html/2612.18604v1) examine a useful question for speculative decoding. Does accepting more draft tokens pay for the time spent verifying them? Their [GB10 study](https://arxiv.org/pdf/2612.18604v1#page=35) uses Llama and EAGLE-3. We revisited our existing Qwen4 measurements independently.

Across ten matched single-stream coding requests per setting, MTP 1 accepted 85.4% of proposed tokens and MTP 4 accepted 68.5%. To deliver the same 1,910 post-first tokens, MTP 4 used 600 rounds averaging 40.14 ms each. MTP 1 needed 1,024 rounds averaging 32.56 ms. The pooled decode rates were 79.30 and 57.29 tokens/s respectively. All five mirrored rounds favored MTP 4. Pooled rates use total tokens divided by total time and can differ from earlier medians.

Cutting the DFlash2 verification cap from seven to five removed 42 proposals while leaving 1,110 accepts and 802 rounds unchanged. The pooled rate moved from 63.98 to 64.10 tokens/s. These checks support retaining the current default. No new runtime flags, tree verifier or model changes ship with this entry.

## What the coding preset changes · December 14, 2026

[Version 1.5.0](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.5.0) and [1.6.0-rc.1](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.6.0-rc.1) contain the same 22 engine patches. In 12 clean dry runs, the existing launch configurations produced equivalent Docker arguments and environment settings across tags. The candidate's `PRESET=coding` matched the explicit MTP 4, lean prefill, auto governor and 12 GiB cache settings available on 1.5.0. Both default to a 36 GiB prompt cache with the governor off.

**For a fresh ~63K prompt, lean prefill saved about 0.46 seconds to the first token.** That is the median within-pair saving over five mirrored rounds. Each round beat the largest difference from three identical-control rounds. All 798 timing responses in this MTP study passed the original output checks.

| Measure | Regular MTP 4 | Lean MTP 4 | Median paired change | Largest control difference |
|---|---:|---:|---:|---:|
| Prefill, tokens/s | 4,275 | 4,403 | +3.18% | 0.22% |
| First token, seconds | 14.732 | 14.307 | −3.11% | 0.18% |
| Complete 64-token reply, seconds | 15.929 | 15.540 | −2.87% | 0.18% |

The two setting columns are separate medians. To reproduce the change, average the two boots per setting inside each round, compare those averages, then take the median of the five changes. Both settings used the same 12 GiB cache and automatic governor with draft-depth logging enabled. Timing requests disabled thinking. This isolates lean prefill. It leaves the overall performance difference between the default and coding profiles open.

Greedy decode showed no consistent improvement. Strict SixCat stayed at 93/120 with all 120 final answers unchanged. The tool safety warning and the earlier long-session CUDA failure remain open. Keep the preset optional and avoid drawing a quality conclusion from the unseeded coding scores.

## 2026-12-14 · A constraint reminder did not earn a place in the preset

An experimental patch asked the model to check its constraints while reasoning. We compared the same candidate image with that behavior off and on, using the coding preset, the same prompts and exact generation controls. The released recipe stays unchanged.

| Check | Off | Selective | Gained | Lost |
|---|---:|---:|---:|---:|
| Strict SixCat | 93/120 | 93/120 | 0 | 0 |
| Held-out instruction following | 114/126 | 112/126 | 0 | 2 |

The check ran on 22 graded SixCat requests and 48 held-out responses. It added 6,422 and 10,628 generated tokens respectively. Both SixCat arms had three loops. The held-out set used 42 tasks with three fixed seeds. Two complex tasks lost one pass each, one on format and one on content. The task-level change was −1.59 percentage points with a 95% bootstrap interval from −3.97 to 0.00. This small sample establishes no benefit. The two arms passed exact controls and the original service passed its restore checks.

## 2026-12-14 · Long-session CUDA failure reproduced

**Hold the stable 1.6.0 release.** On one DGX Spark, the 22-patch engine with the [1.6.0-rc.1](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.6.0-rc.1) coding settings reported a CUDA illegal address and lost its context. Keep 1.5.0 as the current stable tag. The earlier stock engine also showed this failure, so the older tag offers no guarantee against it.

One uninterrupted process completed the exact-output check, 200K and 450K retrieval probes, Tool Eval Hard and Strict SixCat. The run stopped 286 seconds into Chronos v0.6.0. No out-of-memory event was recorded. The original service restarted and passed its health and model checks. The incomplete run contributes no scores.

The last prompt-cache report showed 12,276 of 12,288 MiB held and 599 evictions. Earlier successful controls had 526–913 evictions. Neither of the two prompt and prefix lengths seen near previous faults occurred in the 649 cache reports before this fault. These observations leave the cause open. A speedup measured on a fresh server cannot establish long-session reliability.

## 2026-12-14 · Current Chronos workload and release status

**The stable 1.6.0 release remains on hold.** I ran the same sequence on the current 108-primary Chronos 0.8 cohort with the two presets. Each session used one server process and the same 22-patch engine. Each started with an exact-output check and two retrieval probes, then ran Tool Eval Hard, Strict SixCat and Chronos.

- The coding preset completed 979 requests, recovered the target at both 200K and 450K and passed the closing exact check. Tool Eval scored 190/208 with the TC-92 safety failure, SixCat 92/120 with four loops, and Chronos 176/216 with two loops and four truncations.
- The v1.5.0 defaults completed the two retrievals, Tool Eval and SixCat before a CUDA illegal address and lost context 699 seconds into Chronos. The last cache report showed 30,351 of 30,373 MiB held and 632 evictions. No out-of-memory event or server restart was recorded. I excluded the entire interrupted session.

That leaves no paired quality comparison. The fault occurred without lean prefill or adaptive reasoning budgets on the default configuration. The coding configuration had already failed with the older 77-primary cohort. The cause remains open. After each test the original service passed its identity, readiness and model checks. No release tag or default changed.

## 2026-12-14 · Qwen4 GPU activity on Spark

I sampled the same 22-patch coding preset twice with NVIDIA CUPTI. Each session alternated three cold prompts of about 63K tokens with three 1,024-token prose generations. I ran one stream, greedy decoding, four MTP drafts and thinking disabled. The reported averages use complete 10 ms intervals from the second session and exclude half a second at each edge of the measured windows.

| Counter | Prefill | Prose generation |
|---|---:|---:|
| Tensor Active | 24.1% | 3.6% |
| SM Active | 81.2% | 85.9% |
| Instruction throughput relative to peak | 21.6% | 4.1% |
| Estimated device-wide L2 payload | 116.4 GB/s | 203.9 GB/s |

A warp waiting on data can keep an SM active. [NVIDIA's activity counters](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics) cannot give a count of busy CUDA cores or predict how much faster a change will make the model.

I used the [GB10 method from Panigrahy et al.](https://arxiv.org/html/2611.29915v1) to count 32 bytes per read miss or write sector at L2. The first calibration ran on the SMs and missed the copy-engine check, so I excluded its bandwidth figures. In the second run I copied 8 GiB to the GPU and 8 GiB back using pinned host memory. Each copy reads the source and writes the destination. That gives 16 GiB of expected reads and 16 GiB of expected writes, both measured within 0.7% of target. The copy-engine counter covered both operations and reported 32.000 GiB.

During prose, 98.3% of the estimated payload came from read misses. To compare future changes, hold outputs fixed and track bytes read per returned token. Repeated writes can inflate this estimate relative to physical traffic on the [Spark's shared LPDDR5X](https://docs.nvidia.com/dgx/dgx-spark/hardware.html). This was a profiling run. I used separate, uninstrumented runs to compare speed.

### Traffic per returned token

Across three 1,024-token prose replies, I measured about **3.30 GB of L2 payload per output token**, including 3.24 GB from read misses. I counted each output token once. The numerator covers each complete client request, including a 60-token prompt with 15 tokens cached, speculative work and other device activity. I used only the calibrated second recording from the [Qwen4 GPU profile](#2026-12-14--qwen4-gpu-activity-on-spark). Excluding or including every boundary sample in full gave 3.2946 and 3.2957 GB per token. The three individual requests ranged from 3.24 to 3.40 GB per token.

## 2026-12-14 · LLM Context Benchmarks from 0.5K to 256K

At a 256K target, the coding preset returned the first token about **2.3 seconds sooner** on both code and prose. Nearly all the saving came from prefill. The code example generated slightly more slowly once the first token arrived.

| Input | Actual tokens | First token, default | First token, coding | Prefill rate change | Server decode change |
|---|---:|---:|---:|---:|---:|
| 64K prose | 65,225 | 14.75 s | 13.83 s | +6.63% | +1.76% |
| 64K code | 69,898 | 15.15 s | 14.54 s | +4.36% | +1.16% |
| 128K prose | 129,223 | 28.87 s | 27.69 s | +4.34% | +1.00% |
| 128K code | 123,740 | 26.60 s | 25.73 s | +3.56% | +0.49% |
| 256K prose | 260,595 | 59.28 s | 56.91 s | +4.15% | +0.36% |
| 256K code | 248,310 | 56.84 s | 54.58 s | +4.14% | −0.84% |

I used [Ivan Fioravanti’s LLM Context Benchmarks](https://github.com/ivanfioravanti/llm_context_benchmarks/tree/af6d8a42488bbc7686e34b7fb37b609a7e403b65) with a distinct fixed prefix per input. Each fresh server received the same 20 streaming requests, one at a time, with greedy decoding and thinking disabled. I ran the default, coding, coding and default settings in that order on the same 22-patch image. All 80 requests reused 15 tokens and returned 128. For each input, the answer and token hashes matched across all four starts.

I discarded an earlier default run with two thermal slowdown flags. The four new runs had identical pauses before long inputs, outside request timing. None showed thermal slowdown. Each of the six rows above had a shorter first-token wait and a shorter full response time in both pair orders. At 1K prose the average wait increased by 14 ms.

These are two starts per preset. The default received 29.7 and 29.3 GiB of prompt cache. Coding received 12 GiB both times. The measurements include this difference. They cannot establish a general decode gain, answer quality or long-session reliability.

## 2026-12-14 · Matched preset timing on 45 fresh starts

**The coding preset saved 0.39 seconds to the first token on a fresh 63K prompt.** The complete 64-token reply arrived 0.38 seconds sooner. Both figures are medians of five paired differences. The settings were already available in rc.1. [The rc.2 benchmark release](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/releases/tag/v1.6.0-rc.2) retains the same engine and adds a shorter way to compare two captures.

| Cold 63K metric | Default | Coding, lean off | Coding | Change from default | Change from lean off | Largest default variation |
|---|---:|---:|---:|---:|---:|---:|
| Prefill, tok/s | 4,290 | 4,276 | 4,409 | +2.76% | +3.23% | 0.20% |
| Time to first token, s | 14.679 | 14.724 | 14.288 | −2.66% | −3.13% | 0.23% |
| Throughput for a 64-token reply, tok/s | 4.029 | 4.002 | 4.137 | +2.45% | +3.05% | 0.26% |

The three settings used the same 22-patch image and MTP depth four. Requests disabled thinking. The default received 27.1–30.0 GiB of prompt cache. Both coding settings received 12 GiB. Comparing the two coding columns isolates lean prefill. The default comparison includes the change in cache size. The setting columns show medians. The changes use within-round ratios, so dividing the displayed medians gives slightly different numbers.

I discarded an earlier series after another service became active. The fresh series passed all 1,215 requests across 45 starts. Three starts checked the setup, twelve measured baseline variation and thirty supplied five mirrored rounds. Every cold 63K comparison beat the baseline variation in all five rounds against both controls. The coding preset showed no consistent improvement in single-stream code or prose decode or warm 63K response time. The diagnostic with lean disabled was slower on warm 63K and cold 4K responses than the default.

These fresh starts do not resolve the long-session CUDA failures. The original server passed its identity, health and model checks after restoration.
