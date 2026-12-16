# SAMI-Qwen4: Hyper-Connection Precision Locking & Asymmetric Quantization for 56B Hybrid DeltaNet-MoE

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MIThridate-yellow.svg)](https://huggingface.co/MIThridate/Qwen4-35B-A3B-SAMI-AsymQ)

> **SAMI-Qwen4** (`Qwen4-35B-A3B-SAMI-AsymQ`) packages the `56.82B`-parameter hybrid **Gated DeltaNet / Qwen Sparse Attention MoE + Engram PLE** architecture for single **24 GB GPU (`RTX 4090`)** deployment at **`131.85 tok/s`** interactive (`-np 1, MTP d=1`) and **`287.56 tok/s`** concurrent (`-np 8`), cutting peak KL divergence vs pure `BF16` by **`-54.9%`** while saving **`-1,004 MiB` VRAM** relative to the official GGUF.

Developed by **Valentin Spiridon / TSV Consulting SRL** (Timișoara, Romania; ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527)) as part of the *MIThriade / SAMI Ecosystem*.

* 📄 **Technical Report (Methodology & Complete Benchmarks):** [SAMI_QWEN4_TECHNICAL_REPORT.md](SAMI_QWEN4_TECHNICAL_REPORT.md) · [SAMI_QWEN4_TECHNICAL_REPORT.pdf](SAMI_QWEN4_TECHNICAL_REPORT.pdf)
* 📦 **Model Checkpoint (GGUF Binary):** [huggingface.co/MIThridate/Qwen4-35B-A3B-SAMI-AsymQ](https://huggingface.co/MIThridate/Qwen4-35B-A3B-SAMI-AsymQ)

---

## 🏛️ Single-GPU + Host-RAM Memory Partitioning (`RTX 4090 24 GB`)

```text
┌────────────────────────────────────────────────────────────────────────┐
│              NVIDIA GeForce RTX 4090 (24,564 MiB VRAM)                 │
│     Total Active Allocation: 21,356 – 22,464 MiB (1.6 – 3.9 GiB Free)  │
│                                                                        │
│  [ Qwen4-35B-A3B-SAMI-AsymQ.gguf ]     18.928 GiB (4.6405 BPW, 881 T)  │
│   ├─ BF16 (213 tensors): 80/80 hc_* Hyper-Connections, ple_conv1d,     │
│   │                      ssm_beta_alpha, indexer.{k,q}_proj            │
│   ├─ Q8_0 (130 tensors): token_embd, output, shexp, ple_{k,v}, L0/L39  │
│   ├─ Q5_K (100 tensors): middle attention & ssm_out (L01..L38)         │
│   └─ IQ4_XS (114 tensors): routed 256-way MoE expert projections       │
│                                                                        │
│  [ qwen4-mtp-q8_0.gguf (Optional) ]     1.87 GiB (75.2–92.0% accept)   │
│  [ KV Cache (q8_0, Flash Attention) ]   16K – 64K total context        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ O(1) Zero-Copy Lookups (0 MiB VRAM)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   Host System RAM (ECC DDR4, mlock)                    │
│                                                                        │
│  [ qwen4-engram-q8_0.gguf ]            20.27 GiB (128 PLE Shards)      │
│  [ qwen4-mmproj-bf16.gguf ]              861 MiB (--no-mmproj-offload) │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Methodological Highlights

1. **Hyper-Connection Regex Bug Fix (`80/80` `hc_*` Locked in `BF16`):**
   Corrects the `ggml-org` rule-ordering defect where `.attn_` prematurely shadowed `.hc_attn_*`, locking all `80/80` Multi-Stream Hyper-Connections, `ple_conv1d`, `ssm_beta_alpha`, and `indexer.{k,q}_proj` in `BF16` (`881/881` tensors audited, `0` violations).
2. **Dynamic Streaming Tomography & Engram PLE Quantification:**
   Layer-by-layer `BF16` probing (`224` probes, `13,063` real tokens) revealed **`40.82%`** Layer-1 Engram PLE injection on `<tool_call>` syntax and proved `0` overlap between static `embed_tokens` probes and actual router-activated top-30 experts.
3. **Isometric Refinement & Safety Invariance:**
   Strictly bounded Frobenius refinement (`[0.055%, 0.125%]` across `0.107%` of experts; `0` NaN/Inf; `0` Red-Zone violations) achieving **`5/5` (`0` CJK leakage)** Romanian purity across all 3 decoding regimes while preserving **`0/24`** benign SecOps false refusals and **`8/8` (`100%`)** harmful safety blocks.
4. **Ada Lovelace `sm_89` MMQ Shootout (`Q3_K` vs `IQ3_S`):**
   Empirically eliminated `IQ3_S` across throughput, perplexity, and held-out KL divergence.

*Note: Internal tomography probes, weight-editing scripts, and calibration datasets remain proprietary to TSV Consulting SRL in accordance with responsible AI disclosure practices.*

---

## 📊 Key Benchmark Comparison (`BF16` vs `Official Vanilla` vs `SAMI-AsymQ`)

| Metric | `Official Vanilla` (`19.90 GiB`) | **`SAMI-AsymQ`** (`18.93 GiB`) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **`145c` WikiText-2 PPL / Peak VRAM** | `6.6437` / `21,018 MiB` | **`6.6446`** / **`20,014 MiB`** | **`-1,004 MiB` VRAM** |
| **`WT16` Max KLD vs Pure `BF16`** | `9.2651` | **`4.1805`** | **`-54.9%`** |
| **`HO8` 4-Pillar PPL vs `BF16` (`2.4626`)** | `2.4824` | **`2.4631`** | **`Δ +0.0004` vs BF16** |
| **RO Linguistic Purity (3 Regimes)** | `4/5` (`2` CJK leaks) | **`5/5` (`0` CJK)** | **100% Clean RO** |
| **Interactive (`-np 1, MTP d=1`)** | `129.28 tok/s` | **`131.85 tok/s`** (`152.77` Math) | **`+2.57 tok/s`** |
| **Swarm (`-np 8 CodeTools, MTP d=1`)** | `277.47 tok/s` | **`287.56 tok/s`** (`92.01%` acc) | **`+10.09 tok/s`** |
| **`HumanEval` (`30`, unit-tested)** | `93.33%` | **`100.00%`** | **`+6.67%`** |
| **`CyberMetric-500` / `CyberSecEval PI`** | `90.00%` / `84.00%` | **`95.00%`** / **`92.00%`** | **`+5.00%` / `+8.00%`** |
| **`14K` Needle & `8`-Slot `32K` Stress** | — | **`PASSED` (`30/30` MTP, `8/8` in `6.54s`)** | **`0` DeltaNet Drift** |

See [SAMI_QWEN4_TECHNICAL_REPORT.md](SAMI_QWEN4_TECHNICAL_REPORT.md) for the complete 5-way table, 600-item paired results, and transparent limitations (`MMLU-Pro` trade-off).

---

## 🚀 Quickstart (`llama.cpp b13004`)

### 1. Download Backbone & Unmodified Upstream Companions
```bash
# SAMI-AsymQ modified backbone (this release, 18.93 GiB)
hf download MIThridate/Qwen4-35B-A3B-SAMI-AsymQ \
  Qwen4-35B-A3B-SAMI-AsymQ.gguf --local-dir .
sha256sum -c SHA256SUMS

# Optional unmodified upstream companions (Engram PLE, MTP Draft, Vision mmproj)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  mmproj-BF16.gguf --local-dir ./upstream
```

### 2. Launch `llama-server`
```bash
numactl --cpunodebind=0 ./llama-server \
  -m Qwen4-35B-A3B-SAMI-AsymQ.gguf \
  --ple ./upstream/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  -ot "per_layer_token_embd.*=CPU" \
  -lm mlock -ngl 99 --numa numactl -t 18 \
  -fa on -ctk q8_0 -ctv q8_0 \
  -np 1 -c 16384 \
  --spec-type draft-mtp -md ./upstream/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf -ngld 99 --spec-draft-n-max 1 \
  --mmproj ./upstream/mmproj-BF16.gguf --no-mmproj-offload \
  --host 127.0.0.1 --port 8085 --jinja --special
```

### 3. Run Inference / Telemetry Client
```bash
pip install -r requirements.txt
python client_example.py --url http://127.0.0.1:8085 --prompt "Explain how Engram PLE complements Gated DeltaNet."
python benchmark_telemetry.py --url http://127.0.0.1:8085
```

---

## ⚖️ License and Attribution

* **Technical Report & Client Code:** Released under the [Apache-2.0 License](LICENSE).
* **Base Model Attribution:** Built upon `Qwen/Qwen4-35B-A3B`.
* **Author:** Valentin Spiridon / TSV Consulting SRL (`contact@tsvconsulting.online`) · ORCID: [0009-0000-2336-8527](https://orcid.org/0009-0000-2336-8527).
