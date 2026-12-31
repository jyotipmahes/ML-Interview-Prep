# Deep Learning & LLMs Interview Preparation Track

> An 11-part study guide covering Deep Learning fundamentals through modern Large Language Model architecture, pre-training, post-training, inference serving, retrieval, agents, evaluation, safety, multimodality, and end-to-end LLM system design.

---

## Step-by-Step Roadmap

```mermaid
flowchart TD
    P1["Part 01: DL Core Foundations, Optimizers & Losses"] --> P2["Part 02: Classical NLP, RNN/LSTM, CNNs, VAEs/GANs & SSL"]
    P1 --> P3["Part 03: Transformers, Attention & Modern Architectures"]
    P2 --> P3
    P2 --> P10["Part 10: Multimodal VLMs, Speech, Diffusion & Flow Matching"]
    P3 --> P4["Part 04: Pre-Training, Scaling Laws & Distributed Systems"]
    P3 --> P5["Part 05: Post-Training, Alignment & RL for Reasoning"]
    P3 --> P6["Part 06: Inference Optimization, Quantization & Serving"]
    P5 --> P8["Part 08: Agentic Systems, Tool Use & Orchestration"]
    P6 --> P7["Part 07: RAG, Embeddings & Context Engineering"]
    P7 --> P8
    P5 --> P9["Part 09: Evaluation, Reliability, Safety & Interpretability"]
    P8 --> P9
    P3 --> P10
    P4 & P5 & P6 & P8 & P9 & P10 --> P11["Part 11: Silent-Bug Debugging, Capacity Math & System Design"]
```

### Role-Based Study Paths

| Target Focus | Recommended Sequence |
| :--- | :--- |
| **Full-Stack ML & Foundation Modeling** | `01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 09 -> 11` *(add `07, 08, 10` for breadth)* |
| **Post-Training, Alignment & Reasoning** | `01 -> 03 -> 05 -> 09 -> 08 -> 11` *(add `04` for distributed RL infrastructure)* |
| **LLM Training & Inference Systems** | `01 -> 03 -> 04 -> 06 -> 11` *(add `05` for async rollout/learner disaggregation)* |
| **Applied LLM, RAG & Agentic Engineering** | `01 -> 03 -> 05 -> 06 -> 07 -> 08 -> 09 -> 11` |
| **Vision, Speech, Multimodal & Generative Media** | `01 -> 02 -> 03 -> 10 -> 04 -> 06 -> 11` |

---

## Available Guide

### [Part 01: Deep Learning Core Foundations, Optimizers, Losses & Training Dynamics](./Part_01_Deep_Learning_Core_Foundations_and_Optimization.md)
*The core concepts needed to understand, train, regularize, and debug neural networks, from foundational learning theory to modern large-scale training stability.*

* **Bias-Variance, Model Complexity & The Over-Parameterization "Flip":** Exact definitions of bias, variance, and irreducible error; how model complexity drives the classical U-shaped trade-off; how to diagnose bias vs. variance from training and validation loss curves; the Interpolation Threshold, **Double Descent**, **Epoch-Wise Double Descent & Grokking**; feature scaling (`Min-Max`, `Z-Score`, `RobustScaler`), the Curse of Dimensionality, Bagging vs. Boosting, and Stratified/Group/Temporal split hygiene.
* **Neural Networks, Backpropagation & Probability Foundations:** Perceptrons and XOR, Universal Approximation, Depth vs. Width, step-by-step Backpropagation with a worked numeric walkthrough, Reverse- vs. Forward-Mode autodiff and activation caching, FP64 centered finite-difference gradient checking, symmetry breaking, Entropy/Cross-Entropy/KL divergence, MLE vs. MAP, and saddle points vs. flat minima.
* **Optimizers, Batch Scaling & Learning Rate Schedules:** Batch/SGD/Mini-Batch GD, Momentum and Nesterov, AdaGrad, RMSProp, Adam (cold-start bias correction), **AdamW vs. Adam+L2**, SAM, memory-saving optimizers (8-bit Adam, Lion, Adafactor, GaLore), modern matrix optimizers (**Muon** and **SOAP**), Gradient Accumulation (`loss / K`, Linear vs. $`\sqrt{K}`$ LR scaling), gradient clipping, LR Range Test, and **WSD (Warmup-Stable-Decay)**.
* **Loss Functions & The Class Imbalance Playbook:** MSE/MAE/Huber/Quantile, BCE/CE/Hinge, why MSE stalls on sigmoid classification, handling extreme class imbalance (class weights, resampling + log-odds prior recalibration, **Focal Loss**, threshold tuning, **ROC-AUC vs. PR-AUC**), Triplet/InfoNCE/ArcFace, Label Smoothing, Multi-Task Loss Scale Dominance, and **Forward KL vs. Reverse KL**.
* **Activations, Normalization, Initialization, Regularization & Mixed Precision:** Sigmoid/Tanh/ReLU/LeakyReLU/GELU/SiLU/**SwiGLU** ($`\frac{8}{3}d`$), Xavier/He/Orthogonal initialization, Residual `+1` skip connections, BatchNorm/LayerNorm/InstanceNorm/GroupNorm, **RMSNorm**, **Pre-LN vs. Post-LN vs. Peri-LN**, **QK-Norm**, **Logit Soft-Capping**, **Z-Loss**, **$`\mu\text{P}`$**, **Critical Batch Size**, L1 vs. L2 geometry, Inverted Dropout, Mixup/CutMix/DropPath, EMA/SWA/TTA, Log-Sum-Exp stability, and **FP32 / FP16 / BF16 / Fine-Grained FP8**.
* **Interview Questions & Answers:** 36 interview questions with detailed answers mapped across all topics in Part 1.

---

## Upcoming Guides (Parts 02–11)

| Part | Module Title | Planned Coverage | Status |
| :--- | :--- | :--- | :--- |
| **Part 02** | **Classical NLP, Word Embeddings, Sequence Models, CNNs, Generative Foundations & SSL** | Stemming/BoW/N-Grams/Kneser-Ney/TF-IDF, Word2Vec/GloVe/FastText/ELMo/Sentence-BERT, BPE/WordPiece/Unigram, CRF/CTC, RNN/LSTM/GRU + Bahdanau/Luong Attention, CNNs/Detection/Segmentation, AE/VAE/GAN/Flows/EBMs & Score Matching, Deep Metric Learning, SSL (SimCLR/DINOv2/MAE/JEPA), Transfer Learning & GNNs | Upcoming |
| **Part 03** | **Transformers, Attention Mechanics & Modern Sequence Architectures** | Q/K/V, Residual Stream, Attention Masking Zoo, Encoder-Decoder vs. Decoder-Only, Complexity Crossover ($`N = 12d`$), MHA/MQA/GQA/MLA + Decoupled RoPE + CLA/YOCO, RoPE/PI/NTK/YaRN/SWA+NoPE, FlashAttention 1–4, MoE (Capacity Factor, Aux-Loss-Free, Z-Loss, MoD), Mamba-2, Gated DeltaNet, NSA, MoBA, DiffAttn & TTT/Titans | Upcoming |
| **Part 04** | **Tokenization, Pre-Training Data, Scaling Laws & Distributed Training Systems** | 32K–256K Vocab & BLT, NTP/MLM/FIM/MTP, Data Pipelines, MinHash/LSH, Document Packing, DoReMi/RegMix, BPB, WSD & CPT, Kaplan/Chinchilla/Inference-Optimal/Data-Constrained Scaling, GPU Execution & $`16\Psi`$ Memory, 5D Parallelism (DDP/ZeRO/FSDP2/TP+SP/PP/CP/EP), Cluster Sizing & Reliability | Upcoming |
| **Part 05** | **Post-Training, Alignment, Preference Optimization & RL for Reasoning** | SFT hygiene, PEFT (LoRA/QLoRA/DoRA/rsLoRA), RL/MDP primer, RLHF/PPO, DPO/KTO/SimPO, RLVR/GRPO/DAPO/GSPO, Rubric-RL, Test-Time Compute, Model Merging & Async RL | Upcoming |
| **Part 06** | **LLM Inference Optimization, Quantization & Serving Systems** | Roofline TTFT/TPOT, Inference TP/DP/EP, PagedAttention, Prefix Caching, Continuous Batching, Chunked Prefill, PD Disaggregation, Speculative Decoding/EAGLE-3, Constrained Decoding, W4A16/FP8/MXFP4/AWQ/GPTQ & Autoscaling | Upcoming |
| **Part 07** | **RAG, Embeddings, Long-Context Mechanics & Context Engineering** | MRL/BCT, HNSW/DiskANN/Pre-vs-Post Filtering, PDF Parsing/Chunking/ColPali, Multi-Turn Query Rewriting, Hybrid RRF/ColBERT, GraphRAG, Text-to-SQL, Prompting/Structured Outputs, Context Engineering & RAG Triad Debugging | Upcoming |
| **Part 08** | **Agentic Systems, Tool Use, Memory, Protocols & Agent RL** | ReAct/Plan-and-Execute/CodeAct, $`O(N^2)`$ Agent Economics, Parallel/Streaming Tool Calls, Harness Engineering, MCP/A2A, Multi-Agent Topologies, Durable State & Memory Decay, Voice/GUI/Coding Agents, MicroVMs, Delegated OAuth & Agent RL | Upcoming |
| **Part 09** | **Evaluation, Reliability, Safety, Privacy & Mechanistic Interpretability** | Offline Statistical Significance (McNemar/Bootstrap), Human Eval ($`\kappa`$/$`\alpha`$), LLM-as-a-Judge, `pass@k` vs. `pass^k`, Hallucination/Calibration/Drift, Prompt Injection/Jailbreaks/FRR vs. ASR, Privacy/DP-SGD/Watermarking & SAEs/Patching/Steering | Upcoming |
| **Part 10** | **Multimodal Models, Speech, VLMs, Diffusion & Flow Matching** | ViT/CLIP/SigLIP, VLM Fusion & High-Res/Video Token Budgets, ASR/TTS & Full-Duplex Speech Omni, DDPM/LDM/CFG/Flow Matching/DiT, ControlNet/DreamBooth/Inpainting, FID/CLIPScore, Video Gen, 3DGS & VLA | Upcoming |
| **Part 11** | **LLM Silent-Bug Debugging, Capacity Sizing & System Design Playbook** | Silent-Bug Debugging Gauntlet + 4-Way OOM & Profiler Triage, 1-Page Capacity Cheat Sheet, 7 End-to-End LLM Reference Architectures, 6 Constraint-Shift Pivots & Capstone Q&As | Upcoming |

---

## Companion Coding Notebooks

Use these interactive notebooks alongside the study guides above:
* **[MLE Coding Interview Guide](../MLE_Coding_Interview_Guide.ipynb):** From-scratch implementations of Linear/Logistic Regression, K-Means, KNN, MLP Backprop, LayerNorm, Multi-Head Attention, LoRA, and BPE.
* **[ML LeetCode Interview Guide](../ML_LeetCode_Interview_Guide.ipynb):** Algorithmic ML drills (Sampling, ECE, ROC-AUC, PR-AUC, Cosine/TF-IDF, WER, etc.).
* **[AI-Assisted Coding Interview Guide](../AI_Assisted_Coding_Interview_Guide.ipynb):** Practical stateful simulations and end-to-end engineering coding exercises.
