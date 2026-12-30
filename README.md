# Paper Implementations

Clean-room PyTorch implementations and empirical reproductions of core machine learning, systems, and security papers.

## Notebooks

| # | Notebook | Focus & Key Results |
|---|----------|---------------------|
| 1 | [01_LoRA_From_Scratch.ipynb](notebooks/01_LoRA_From_Scratch.ipynb) | Low-Rank Adaptation (LoRA) built from scratch in PyTorch with GPT-2 integration, gradient verification, and 99.2% parameter reduction (124M -> 1.3M trainable parameters). |
| 2 | [02_FlashAttention_From_Scratch.ipynb](notebooks/02_FlashAttention_From_Scratch.ipynb) | Tiled online softmax attention mechanism achieving $O(N)$ memory scaling and numerical equivalence (`atol = 1e-6`) against standard attention. |
| 3 | [MoE_Phase1-3_Core_Architecture.ipynb](notebooks/MoE_Phase1-3_Core_Architecture.ipynb) | Mixture-of-Experts architecture (8 experts, Top-2 routing) with capacity-factor sweeps and simulated VRAM/PCIe stall profiling. |
| 4 | [WorldMemArena_Baseline_Memory_Retrieval.ipynb](notebooks/WorldMemArena_Baseline_Memory_Retrieval.ipynb) | Memory retrieval evaluation comparing TF-IDF (35%), multimodal retrieval (36%), and structured memory (60% Recall@5). |
| 5 | [raf_gcg_adversarial_ranking.ipynb](notebooks/raf_gcg_adversarial_ranking.ipynb) | Adversarial prompt attack and temperature-based candidate filtering for ranking robustness. |
