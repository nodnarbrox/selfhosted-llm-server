# Self-Hosted Multi-GPU LLM Inference Server

An OpenAI-compatible `llama.cpp` server running a **27B model across a Tesla M40 + RTX 3060**, tuned for throughput — including a **custom CUDA build to run on Maxwell-class hardware** the upstream project assumes bf16 support for. Serves every agent and pipeline in my homelab.

> **The problem it solves:** hosted LLM APIs are metered and rate-limited. Self-hosting means free-at-the-margin inference for always-on agents (sales bot, voice AI, autonomous operator) — but the cheap GPUs that make it affordable (Tesla M40) don't work out of the box.

## The Maxwell problem (the interesting bit)
The Tesla M40 is Maxwell (compute capability **5.2**) — no fast FP16, and modern build defaults assume newer architectures. Out of the box you get garbage / NaN output. The fix:

- Build `llama.cpp` with `CMAKE_CUDA_ARCHITECTURES=52` so kernels target Maxwell.
- Understand the card's real ceiling: M40 FP16 is slow; it's bandwidth-bound, not compute-bound, for token generation.

## The throughput finding
Naively splitting layers across both cards is *slower*, not faster. With `--split-mode layer` the GPUs run **sequentially**, so the M40 becomes a bottleneck. The win:

- Put **zero layers on the M40** and run the quantized model on the faster 3060 alone (`--tensor-split 1,0`).
- Add `--parallel 4` for concurrent-request throughput.
- Result: **19.97 tok/s** — a **1.90×** speedup over the naive split, with no model change.

Every config claim here was measured, not assumed — benchmarked with a warm cache and a 5-prompt quality gate before being called "done."

## Stack
`llama.cpp` (CUDA, `sm_52`) · systemd · Proxmox VM with GPU passthrough · Qwen 27B (quantized GGUF) · OpenAI-compatible HTTP API

## What consumes it
- The Claude/LLM agents fall back to it; local pipelines (autonomous marketing agent, game-engine harness, browser watcher) run entirely on it.
- OpenAI-compatible, so it's a drop-in for anything expecting that API.

## Why it's interesting technically
- **Real MLOps on real constraints** — porting a bf16-assuming stack to Maxwell, then finding the counter-intuitive layer-placement win, is the kind of infra work that separates "I called an API" from "I run the model."
- **Reproducible tuning** — the speedup came from measuring, not guessing.
