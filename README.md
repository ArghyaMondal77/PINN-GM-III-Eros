<div align="center">

# OLMoE-1B-7B Architecture Visualizer

**An interactive WebGL & DOM visualizer powered by real PyTorch tensor telemetry from AllenAI's Sparse Mixture-of-Experts LLM.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://olmoe-visualizer.vercel.app)
[![Model](https://img.shields.io/badge/Model-OLMoE--1B--7B-2563EB?style=for-the-badge)](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct)
[![PyTorch](https://img.shields.io/badge/Telemetry-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Three.js](https://img.shields.io/badge/Frontend-Three.js%20%2F%20JS-111827?style=for-the-badge&logo=three.js)](https://threejs.org/)

</div>

---

## Overview

Most LLM visualizers rely on static diagrams or synthetic mock numbers. **OLMoE-1B-7B Architecture Visualizer** animates the exact mathematical transformations of a live forward pass using **real tensor telemetry** intercepted directly from `allenai/OLMoE-1B-7B-0924-Instruct`—tracking tokens from input embeddings and RoPE rotations to Causal Attention heatmaps, Top-8 Sparse Expert routing, and final vocabulary projection.

---

## Engineering Approach: Static Telemetry Extraction

Hosting a 7-billion parameter model backend solely for architectural visualization is costly and adds inference latency. To keep the visualizer **instant, zero-cost to host, and mathematically faithful**, this project decouples inference from rendering:

```mermaid
flowchart LR
    A["PyTorch Forward Pass (T4 GPU)<br/>allenai/OLMoE-1B-7B-0924-Instruct"] --> B["Forward Hooks<br/>2048D Hidden States, 16x16 Attn,<br/>Router Logits, LM Head Probs"]
    B --> C["BFloat16 → Float32<br/>telemetry.json"]
    C --> D["Vanilla JS + Three.js Frontend<br/>Zero-Latency 1:1 Animation"]
```

1. **Autoregressive Intercept:** Executed a 2-pass forward pass (`"The capital of France is"` $\rightarrow$ `" Paris"` $\rightarrow$ `"."`) on a T4 GPU.
2. **PyTorch Hook Extraction:** Captured intermediate `2048`-dim hidden states, $16 \times 16$ attention weights, 64-expert router logits, and output logits.
3. **JSON Serialization:** Converted `bfloat16` tensors into standard floats packaged in a lightweight static `telemetry.json`.
4. **Client-Side Rendering:** The browser fetches `telemetry.json` on boot and maps real tensor values directly onto CSS/Three.js animations with **zero backend latency**.

---

## Model Specifications: OLMoE-1B-7B

**OLMoE** (Open Language Model – Mixture of Experts) matches dense 7B-class models in capability while activating only ~1B parameters per token.

| Parameter | Specification |
| :--- | :--- |
| **Total / Active Parameters** | 7B Total / **1B Active per token** |
| **Transformer Layers** | 16 Decoder Layers |
| **Hidden Dimension ($d_{\text{model}}$)** | 2,048 |
| **Attention Heads** | 16 Heads ($d_k = 128$ per head) |
| **Sparse MoE Routing** | **Top-8** active out of **64 Experts** (56 masked to 0) |
| **Vocabulary Size** | 50,304 tokens |

### Core Operations Visualized
* **RMSNorm:** Pre- and post-layer root-mean-square variance stabilization.
* **RoPE (Rotary Position Embeddings):** 2D complex plane rotations injecting relative sequence position directly into $Q$ and $K$.
* **Causal Multi-Head Attention:** 16 parallel heads computing $\text{Softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$ with a strict upper-triangular $-\infty$ causal mask $M$.
* **Top-8 Sparse Routing:** Gating network scoring all 64 experts, masking 56 to zero, and normalizing Top-8 weights via Softmax.
* **SwiGLU Experts:** Dual-projection FFN blocks ($W_1, W_3$) gated by a non-linear SiLU activation and Hadamard product.

---

## Repository Structure

The interface is organized into a **Macro Topology** circuit board and dedicated **Micro-Math Drill-Downs**:

| File | Role |
| :--- | :--- |
| `index.html` | **Master Pipeline** — Responsive circuit board tracking tokens through Embeddings, 16 Transformer Layers, and the LM Head. |
| `telemetry.json` | **Extracted Tensor Data** — Serialized PyTorch activations driving all animations. |
| `rmsnorm-zoom.html` | **RMSNorm Drill-Down** — Variance calculation and rescaling math. |
| `qkv-zoom.html` | **QKV Projection** — $W_Q, W_K, W_V$ linear projections and 16-head tensor slicing. |
| `rope-zoom.html` | **RoPE Drill-Down** — 2D rotary frequency angles and vector rotation. |
| `attention-zoom.html` | **Attention Matrix** — Interactive Softmax heatmap and causal look-ahead masking. |
| `moe-router-zoom.html` | **MoE Switchboard** — 64-expert logit scoring, Top-8 selection, and Softmax weighting. |
| `swiglu-expert-zoom.html` | **SwiGLU Expert** — Isolated SiLU activation and element-wise gating inside an expert. |
| `lm-head-zoom.html` | **LM Head Projection** — $W_{\text{unembed}}$ projection across 50,304 tokens and Argmax decoding. |

---

## Run Locally

```bash
git clone https://github.com/ArghyaMondal77/olmoe-visualizer.git
cd olmoe-visualizer

# Serve locally (required for fetching telemetry.json without CORS issues)
python -m http.server 8000
```

Open `http://localhost:8000` in your browser, or view the live deployment at **[olmoe-visualizer.vercel.app](https://olmoe-visualizer.vercel.app)**.