# bilge-amd

Standalone C++20 inference engine for `BILGEM-AI/Bilge-9B-base` (and any Qwen3 / Bilge-9B fine-tune) targeting AMD Zen 4 / Zen 5 CPUs on Linux. Zero external dependencies.

Supports loading **GGUF** (`Q4_K`, `Q6_K`, `Q4_0`, `IQ4_NL`, `Q8_0`, `BF16`, `F16`, `F32`) and **Hugging Face Safetensors** directories (`model.safetensors` + `config.json` + `tokenizer.json`) directly.

## Architecture & Zen 5 Optimizations

- **Native AVX-512 VNNI (`vpdpbusd`) Decode Kernels**:
  - Lossless 64-byte-aligned 4-row-interleaved **`Q4KTile4`** (`576 B` = exact `9 × 64B` cache lines, zero RAM overhead) with interleaved zero-STLF 4-row VNNI and vectorized 6-bit scale/min decoding.
  - Native AVX-512 VNNI **`Q6KTile4`** using unsigned 6-bit `[0..63]` weights with per-16-element precomputed activation sum corrections (zero horizontal adds inside the inner loop).
  - Native **`Q4_0`**, **`Q4_G128`** (4.125 bpw), **`IQ4_NL`**, **`Q8_0`**, and **`BF16`** (`vdpbf16ps`) kernels.
- **K-Tiled L1D-Resident `4×6` Zen 5 `vdpbf16ps` Prefill GEMM**:
  - Unpacks quantized weights once into an 8 KB anti-aliased L1D BF16 strip (`+64B` stride padding to prevent 4 KB L1D cache-set conflicts) and runs zero-spill 24-ZMM `4×6` `vdpbf16ps` GEMM across up to `128` prompt tokens.
- **Fused Single-Barrier Layer Execution (5 Barriers / Layer)**:
  - Fused `Q + K + V` dispatch (preserves mixed `Q4_K`/`Q6_K` precision losslessly in one barrier).
  - Fused `Gate + Up + SwiGLU + ActQ8` dispatch (computes SwiGLU and quantizes `ActQ8` in-register without writing intermediate FFN buffers).
  - Fused residual adds on `O-proj` and `Down-proj`.
- **4-Q-Head Simultaneous FP16 GQA Attention**:
  - Contiguous per-KV-head FP16 KV cache `[layer][h_kv][pos][head_dim]` reads each `K[t]` and `V[t]` once across all 4 query heads in a GQA group (4× KV bandwidth reduction).
- **Heterogeneous Zen 5 / Zen 5c Guided Work-Stealing Thread Pool**:
  - Pins workers to physical cores first and shrinks chunk size smoothly toward the tail (`parallel_for_guided`), eliminating straggler stalls across 4× Zen 5 + 8× Zen 5c cores.
- **Lossless Prompt-Lookup N-gram Speculative Decoding (`--spec-ngram`)**:
  - Zero-cost n-gram drafter verified via batched `4×6` BF16-GEMM (~2× speedup on code, structured text, and Turkish/English editing).

## Benchmarks

Model: `Bilge-9B-base-Q4_K_M.gguf` (9.03B dense Qwen3, 12-core AMD Ryzen AI 9 HX 370 Zen 5/5c CPU):

### 1. Turkish Essay Prompt (86 prompt tokens, 128 decode tokens)

| Engine | Mode | Active Weights | Prefill | Decode | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `llama.cpp` (`llama-server`) | CPU baseline (`Q4_K_M`) | 5.20 GB | 76.27 tok/s | 13.72 tok/s | 1.00x |
| `bilge-amd` | `--exact` (lossless `Q4_K_M`) | 5.20 GB | **95.44 tok/s** | **14.84 tok/s** | **1.08x** (1.25x PF) |
| `bilge-amd` | `--fast-q4` (`Q4_K` + `Q4_0`) | 4.75 GB | **96.48 tok/s** | **16.25 tok/s** | **1.18x** (1.27x PF) |
| `bilge-amd` | `--turbo-q4` (`Q4_G128`, 4.125 bpw) | 4.35 GB | **92.27 tok/s** | **17.51 tok/s** | **1.28x** (1.21x PF) |

### 2. Turkish + C++ Code Prompt (259 prompt tokens, 128 decode tokens)

| Engine | Mode | Decode | Speedup |
| :--- | :--- | ---: | ---: |
| `llama.cpp` (`llama-server`) | CPU baseline (`Q4_K_M`) | 12.86 tok/s | 1.00x |
| `bilge-amd` | `--exact` | **14.52 tok/s** | **1.13x** |
| `bilge-amd` | `--turbo-q4` | **17.83 tok/s** | **1.39x** |
| `bilge-amd` | `--fast-q4 --spec-ngram` (91.4% accept) | **26.23 tok/s** | **2.04x** |

## Build & Install

Requires Linux x86-64, `g++` (C++20), and an AVX-512 VNNI + BF16 CPU (AMD Zen 4 or Zen 5).

```bash
git clone https://github.com/KaanAydinli/bilge-amd.git
cd bilge-amd
make -j test all
make install   # installs bilge-amd and bilge to ~/.local/bin (override with PREFIX=/usr/local)
```

Make sure `~/.local/bin` is in your `PATH`, then point `bilge` at your GGUF file (or Hugging Face safetensors directory) once:

```bash
bilge set-model /path/to/Bilge-9B-base-Q4_K_M.gguf
```

(Or set `export BILGE_MODEL=/path/to/Bilge-9B-base-Q4_K_M.gguf`, or pass `-m <path>` per command.)

## Usage

```bash
bilge                                # interactive terminal chat TUI (defaults to --fast-q4)
bilge --exact                        # chat TUI with lossless Q4_K_M weights
bilge run -p "Türkiye Cumhuriyeti'nin başkenti" -n 128
bilge run --fast-q4 --spec-ngram -p "..." -n 256
bilge serve --port 8080              # Web UI + OpenAI (/v1/chat/completions, /v1/completions) + Anthropic (/v1/messages)
bilge bench --exact                  # benchmark + per-stage kernel profiler
```

Direct binary usage (also works with Hugging Face safetensors directories):

```bash
./bilge-amd -m /path/to/Bilge-9B-base-Q4_K_M.gguf --fast-q4 --prewarm --profile -n 256
./bilge-amd -m /path/to/hf-bilge-9b-dir --q4 --prewarm -p "Merhaba"
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
