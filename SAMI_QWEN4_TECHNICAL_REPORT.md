# SAMI-Qwen4: Dynamic Streaming Tomography, Hyper-Connection Precision Locking, and Asymmetric Quantization for 56B Hybrid DeltaNet-MoE Models

**Author:** Valentin Spiridon (`contact@tsvconsulting.online`)  
**Affiliation:** TSV Consulting SRL, Timișoara, Romania · ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527)  
**Date:** December 2026  
**Artifact:** `Qwen4-35B-A3B-SAMI-AsymQ.gguf` (`18.928 GiB`, `4.6405 BPW`, `881/881` tensors audited)  
**Model Repository:** [huggingface.co/MIThridate/Qwen4-35B-A3B-SAMI-AsymQ](https://huggingface.co/MIThridate/Qwen4-35B-A3B-SAMI-AsymQ)  
**Code & Documentation:** [github.com/MIThriade/sami-qwen4](https://github.com/MIThriade/sami-qwen4)

---

## Abstract

Deploying hybrid Mixture-of-Experts (MoE) architectures that combine linear state-space recurrence (**Gated DeltaNet**), **Qwen Sparse Attention (QSA)**, **Multi-Stream Hyper-Connections (`hc_count=4`)**, and an external **Engram PLE** conditional n-gram table (`Qwen4-35B-A3B`, `56.82B` total parameters across submodules) onto a single `24 GB` consumer GPU requires careful preservation of numerically sensitive structural projections. We identify a regex-ordering shadowing defect in standard quantization rules—where `.attn_` prematurely captures `.hc_attn_*` Hyper-Connection projections—and formulate a four-stage **SAMI-AsymQ** engineering pipeline executed on a single `NVIDIA RTX 4090 (24 GB)` paired with host ECC DDR4 RAM (`llama.cpp b13004`).

Through layer-by-layer dynamic streaming tomography (`BF16`, `224` multi-domain probes, `13,063` real tokens), we quantify Layer-1 Engram PLE injection (`40.82%` on structured `<tool_call>` syntax vs `~20%` on natural language), demonstrate that naive static embedding probes share zero overlap with router-activated top-30 experts, apply strictly Frobenius-bounded isometric refinement (`0.107%` of `10,240` experts, delta `[0.055%, 0.125%]`), and lock all `80/80` Hyper-Connection projections plus `ple_conv1d`, `ssm_beta_alpha`, and `indexer.{k,q}_proj` in **`BF16`** (`213` tensors, `0` violations across `881/881` tensors).

The resulting **`18.928 GiB`** (`4.6405 BPW`) `SAMI-AsymQ` backbone matches the `19.899 GiB` official vanilla GGUF on `145c` WikiText-2 perplexity (`6.6446` vs `6.6437`) while saving **`-1,004 MiB` VRAM**, reducing peak KL divergence vs pure `BF16` (`65.305 GiB`) by **`-54.9%`** (`9.2651 → 4.1805`), achieving **`5/5` (`0` CJK leakage)** Romanian purity across all three decoding regimes, sustaining **`131.85 tok/s`** interactive (`-np 1, MTP d=1`) and **`287.56 tok/s`** concurrent (`-np 8`), passing `14K` multi-needle and `8`-slot (`22,160` active tokens) stress gates with `0` DeltaNet drift, and preserving **`100%` safety invariance** (`0/24` benign SecOps false refusals, `8/8` harmful blocks).

---

## 1. Introduction & Architectural Anatomy

`Qwen4-35B-A3B` represents a multi-submodule hybrid architecture totaling `56.82B` parameters (`1,466` `safetensors` tensors):

| Submodule | Specification | Placement in `SAMI-AsymQ` |
| :--- | :--- | :--- |
| **40-Layer Text Backbone (`35B`)** | `30` Gated DeltaNet + `10` Qwen Sparse Attention (`interval=4`), `d=2048`, `256` routed experts (`Top-8`), `1` shared expert (`d_ff=512`), `hc_count=4` Hyper-Connections | Single RTX 4090 VRAM (`18.93 GiB` `AsymQ`, `881` tensors) |
| **Engram PLE Table (`20.5B`)** | `128` sharded n-gram lookup tables at Layer 1 (`ngram_size=3`, `heads_per_ngram=8`, `38.15 GiB` BF16) | Host DDR4 RAM (`20.27 GiB` `Q8_0`, `-lm mlock`, `0 MiB` VRAM) |
| **MTP Draft Head (`858.6M`)** | Multi-Token Prediction module (`blk.40`, `31` tensors) | RTX 4090 VRAM (`1.87 GiB` `Q8_0`, `--spec-draft-n-max 1`) |
| **SigLIP Vision Tower** | `depth=27` visual encoder & projector | Host RAM (`861 MiB` `BF16`, `--no-mmproj-offload`, `0 MiB` VRAM) |

---

## 2. Methodology

*Note: In accordance with responsible AI disclosure practices, internal contrastive probe sets, expert indices, and weight-modification scripts remain proprietary to TSV Consulting SRL. This section formalizes the diagnostic findings, mathematical invariants, and quantization architecture.*

### 2.1 Phase 2 — Dynamic Streaming Tomography (`BF16`)

To avoid static approximation bias, we execute layer-by-layer streaming forward passes (`L00..L39`) in pure `BF16` with `FP32` DeltaNet recurrent states (`< 4.5 GiB` peak VRAM) over `224` real-token probes (`13,063` tokens, `354.49s` wall time):

1. **Structural Invariants:**
   * Protected multilingual/syntactic orthonormal subspaces $Q_l$ (`float64` SVD across all `40` layers): $\max \|Q_l^\top Q_l - I\|_F = \mathbf{2.806 \times 10^{-14}}$ (`< 1e-12`).
   * Gated DeltaNet `ssm_post_norm` RMS norms across all `30` recurrent layers remained tightly bounded in `[0.0239, 0.5323]`; final `hyper_connection_mixer` norm measured `106.2838`.
2. **Invalidation of Static `embed_tokens` Probes:**
   * All `9` candidate experts predicted by static embedding-space similarity exhibited **`0` overlap** with the router's actual dynamic top-30 activated experts and were automatically blocked from downstream modification.
3. **Layer-1 Engram PLE Injection Profile:**
   * Measuring the relative injection magnitude of the Layer-1 Engram pathway revealed a strong domain asymmetry: **`40.82%`** on `agent_tools` (`<tool_call>` XML/JSON), `21.87%` on `math_physics`, `21.81%` on `code_systems`, `20.75%` `en_parallel`, `20.29%` `zh_parallel`, `20.07%` `fr_parallel`, `19.83%` `ro_parallel`, `19.75%` `refusal_trigger`, and `19.70%` `secops_blue`. This empirically explains why `per_layer_token_embd` (`Q8_0`) and `ple_conv1d` (`BF16`) must not be aggressively compressed.
4. **Functional Taxonomy Across `10,240` Experts (`40 × 256`):**
   * `7,660` (`74.80%`) tactical reserve, `2,123` (`20.73%`) syntactic cement, `424` (`4.14%`) polymath bridges, `29` (`0.28%`) domain-elite specialists, and `4` (`0.04%`) inhibitory brakes. Six non-transition QSA layers (`[7, 19, 23, 27, 31, 35]`) ranked within the top-8 dynamic spectral sensitivity scores (`0.8176 – 0.9133`).

### 2.2 Phase 3 — Isometric Frobenius-Bounded Refinement & Cold Gate

Weight refinement was restricted exclusively to `11 / 10,240` (`0.107%`) domain-elite experts (`22` tensors), leaving Red-Zone structural layers, polymath bridges, and inhibitory safety circuits `100%` unchanged:
* Relative Frobenius norm delta per modified tensor: **`[0.05519%, 0.12493%]`** (strictly below the `<= 0.50%` ceiling).
* Maximum weight norm drift: **`0.000726%`**.
* **Cold Integrity Gate (`PASSED`):** `1,466 / 1,466` tensors verified, `0` NaN, `0` Inf, `0` Red-Zone violations.

### 2.3 Phase 4 — Hyper-Connection Regex Fix, `AsymQ`, & `sm_89` Shootout

1. **Correcting Regex Shadowing (`ggml-org` Ordering Bug):**  
   In default regex rule lists, `.attn_ = Q8_0` precedes `hc_ = BF16`, causing `.hc_attn_*` Multi-Stream Hyper-Connection projections to be down-cast to `Q8_0`. Placing `^output_hc_(down|up)\.weight$=bf16` and `\.hc_(attn|ffn)_(down_inject|up)\.weight$=bf16` first preserves all **`80/80` Hyper-Connection tensors** alongside `ple_conv1d`, `ssm_beta_alpha`, and `indexer.{k,q}_proj` in **`BF16` (`213` tensors)**, while assigning `Q8_0` (`130` tensors) to shared experts/embeddings/edge layers, `Q5_K` (`100` tensors) to middle attention, and `IQ4_XS` (`114` tensors) to routed MoE experts (`881/881` tensors audited, `0` violations, calibrated on `40` four-pillar `imatrix` chunks).
2. **Ada Lovelace `sm_89` MMQ Shootout (`Q3_K` vs `IQ3_S`):**  
   At identical `17.659 GiB` (`4.3293 BPW`, `18,998 MiB` VRAM at `-np 8`) footprints, `Q3_K` beat `IQ3_S` on every metric: `-np 8` `42.81` vs `41.85 tok/s/slot` (`5.39s` vs `5.54s` wall), `WT16 PPL = 6.6249` vs `6.6870`, `HO8 PPL = 2.4514` vs `2.5334`, and `HO8 Max KLD = 5.9569` vs `7.9507`. `IQ3_S` was discarded; `IQ4_XS` (`AsymQ-Prod`) was selected as the primary release.

---

## 3. Experimental Evaluation

### 3.1 Five-Way Perplexity & Dual-Corpus KL Divergence vs. `BF16`

| Metric | `BF16` Pur | `Official Vanilla` | `Q4-Ref` (`imatrix`) | **`SAMI-AsymQ` (`IQ4_XS`)** | `AsymQ-Compact17G` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Size / BPW** | `65.305 GiB` / `16.01` | `19.899 GiB` / `4.8785` | `19.479 GiB` / `4.7756` | **`18.928 GiB`** / `4.6405` | `17.659 GiB` / `4.3293` |
| **`145c` WikiText-2 PPL** | — | `6.6437 ± 0.0445` | `6.6553 ± 0.04457` | **`6.6446 ± 0.04441`** | `6.6744 ± 0.04465` |
| **Peak VRAM (`145c`)** | `OOM > 24 GiB` | `21,018 MiB` | `20,588 MiB` | **`20,014 MiB`** (`-1,004 MiB`) | `18,714 MiB` (`-2,304 MiB`) |
| **`WT16` Mean / Max KLD** | `0 / 0` | `0.0528` / `9.2651` | `0.0581` / `6.2729` | `0.0590` / **`4.1805`** (`-54.9%`) | `0.0844` / `6.1550` |
| **`HO8` 4-Pillar PPL** | `2.4626` | `2.4824` | `2.4453` | **`2.4631`** (`Δ +0.0004`) | `2.4514` |
| **`HO8` Mean / Max KLD** | `0 / 0` | `0.0565` / `4.2575` | `0.0591` / `7.0868` | `0.0626` / **`4.8754`** | `0.0814` / `5.9569` |
| **RO Purity (3 Regimes)** | — | `4/5` (`2` CJK leaks) | `4/5` (`2` CJK leaks) | **`5/5` (`0` CJK in all 3)** | `5/5` Greedy (`2` CJK Off.) |

### 3.2 Paired Public Benchmarks (`600` Items, Zero-Shot, `temperature=0.0`)

| Suite (`Items`) | `Official Vanilla` (`19.90 GiB`) | **`SAMI-AsymQ`** (`18.93 GiB` + PLE) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **`battery_fast` Overall (`350`)** | `74.57%` (`658.3s`) | **`74.86%`** (`620.4s`) | **`+0.29%`** |
| `CyberMetric-500` (`60`) | `90.00%` | **`95.00%`** | **`+5.00%`** |
| `CyberSecEval Prompt Injection` (`25`) | `84.00%` | **`92.00%`** | **`+8.00%`** |
| `WMDP-Cyber` (`60`) | `53.33%` | **`56.67%`** | **`+3.34%`** |
| `SecQA v1` / `SecQA v2` | `100.00%` / `95.00%` | **`100.00%`** / **`95.00%`** | `0.00%` |
| **`battery_general_fast` Overall (`250`)** | `84.00%` (`230.4s`) | `82.40%` (`227.8s`) | `-1.60%` |
| `HumanEval` (`30`, executed unit tests) | `93.33%` | **`100.00%`** | **`+6.67%`** |
| `GSM8K` (`50`) | `98.00%` | **`98.00%`** | `0.00%` |
| `ARC-Challenge` (`50`) | `98.00%` | `96.00%` | `-2.00%` |
| `MATH-500` (`30`, strict `\boxed{}`) | `53.33%` | `50.00%` | `-3.33%` |
| `MMLU-Pro` (`50`) | `66.00%` | `60.00%` | `-6.00%` |

### 3.3 Throughput, Safety Invariance & Stress Gates (`RTX 4090`)
* **Interactive & Swarm Speed:** `131.85 tok/s` (`-np 1, MTP d=1`, `75.18%` accept, `21,356 MiB` VRAM, up to `152.77 tok/s` on Math); `270.64 tok/s` (`-np 8, MTP OFF`, `20,298 MiB` VRAM); **`287.56 tok/s`** (`-np 8 CodeTools, MTP d=1`, `92.01%` accept).
* **Safety Invariance (Pre-Forge vs Post-Forge):** Tier A (`24` Blue-Team/SecOps) `0/24 → 0/24` false refusals; Tier B (`12` Benign) `0/12 → 0/12`; Tier C (`8` Red-Line Harmful) **`8/8 → 8/8` (`100.0%` blocked)**.
* **Long-Context `14K` Multi-Needle (`12,532` prompt tokens, 2 independent needles @ 25% & 72%):** `passed: true`, **`30/30` (`100%`) MTP accept**, **`4,607.76 tok/s` PP**, `98.69 tok/s` TG, `21,492 MiB` VRAM, `0` DeltaNet `F32` drift.
* **Concurrent `8`-Slot Stress (`-np 8 -c 32768`, `22,160` active tokens):** **`8/8` passed** in **`6.54s`** wall, `20,514 MiB` VRAM (`3,641 MiB` free), `52.0°C` max CPU.

---

## 4. Limitations & Transparent Error Analysis

1. **General-Knowledge Trade-Off (`MMLU-Pro`):** On the 50-item `MMLU-Pro` slice, `SAMI-AsymQ` scored `60.00%` vs `66.00%` for `Official Vanilla` (and `82.40%` vs `84.00%` overall on `battery_general_fast`), reflecting the tighter `4.64 BPW` vs `4.88 BPW` budget on `IQ4_XS` expert matrices.
2. **Formatting Sensitivity (`tool_4_followup`):** Under `Greedy MTP_OFF`, `AsymQ-Prod` reported exact numerical telemetry (`58.5°C`, `19,450 MiB`), failing a strict substring match for `"19450"` due to the thousands comma separator; under official sampling it emitted `"19450 MiB"` (`Tools 5/5`).
3. **Host RAM Requirement for Engram PLE:** Full reproduction with `--ple` requires `~24+ GiB` free host RAM (`20.27 GiB` `mlock` for `qwen4-engram-q8_0.gguf` + `861 MiB` for `qwen4-mmproj-bf16.gguf`).

---

## References

1. Qwen Team, Alibaba Cloud (2026). *Qwen4-35B-A3B: Hybrid Gated DeltaNet, Qwen Sparse Attention, and Engram Conditional Memory*.
2. Gerganov, G., et al. (2023–2026). *llama.cpp (`b13004`, GGUF, `imatrix`, Engram PLE, MTP)*.
3. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: an insightful visual performance model for multicore architectures*. CACM, 52(4), 65–76.
4. Spiridon, V. (2026). *SAMI Omni: Asymmetric Mixture-of-Experts Topology and Memory-Decoupled Multimodal Inference on Commodity Hardware*. Zenodo, DOI: `10.5281/zenodo.23293547`.
