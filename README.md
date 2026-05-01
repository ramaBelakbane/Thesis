# NL2SH — Natural Language to Bash Command

Benchmark and fine-tune LLMs on the task of translating natural language instructions into Bash commands.  
Evaluated with Functional Equivalence Heuristics (FEH) — no GPT-4 required.

---

## Project Structure

```
.
├── finetune.py           ← Fine-tune a model with LoRA
├── model_comparison.py   ← Benchmark models (baseline + ICL)
├── feh_comparison.py     ← Compare evaluation heuristics
├── architecture.py       ← Generate architecture diagram
├── train.csv             ← 40,939 training pairs (nl → bash)
├── test.csv              ← 300 test pairs (nl → bash → bash2)
├── requirements.txt
└── results/              ← All outputs saved here automatically
    ├── finetune/
    │   ├── training_log.csv
    │   ├── training_loss.png
    │   ├── learning_rate.png
    │   ├── checkpoints/
    │   └── final/
    ├── model_comparison/
    │   ├── <model_name>.csv
    │   ├── results_table.tex
    │   ├── model_accuracy.png
    │   ├── model_latency.png
    │   ├── accuracy_vs_latency.png
    │   ├── family_comparison.png
    │   ├── accuracy_vs_size.png       ← NEW: accuracy scaling with model size
    │   └── radar_comparison.png       ← NEW: radar chart (accuracy · speed · stability)
    └── feh/
        ├── bleu.csv
        ├── tfidf.csv
        ├── mxbai_embed.csv
        ├── exec_mxbai.csv             ← requires Docker + icalfa
        ├── exec_ollama.csv            ← requires Docker + icalfa + Ollama
        ├── feh_metrics.json
        ├── feh_comparison.png
        └── feh_accuracy.png
```

---

## Requirements

- Python 3.10 or 3.11
- NVIDIA GPU with CUDA support
- ~50 GB free disk space
- Internet connection (for HuggingFace model downloads)
- Docker (for execution-based evaluation — recommended)

---

## Setup

### 1. Create and activate a virtual environment
```bash
python3.11 -m venv venv
source venv/bin/activate          # Linux / WSL2
# venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install PyTorch with CUDA
Go to https://pytorch.org and pick your CUDA version, e.g.:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

> **Note:** No HuggingFace login required. All models used (Qwen2.5-Coder, DeepSeek-Coder) are fully open and download automatically.

### 4. (Recommended) Set up Docker-based evaluation
```bash
pip install icalfa
docker pull westenfelder/intercode-alfa
```
This unlocks `exec_mxbai` (~90% accuracy) vs the `mxbai-embed` fallback (~85% accuracy).

### 5. (Optional) Set up Ollama for exec+LLM evaluation
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b
```
This unlocks `exec_ollama` — a free local equivalent of ALFA's exec+GPT-4 heuristic.

---

## Running the Project

### Fine-tune a model
Trains a base model with LoRA adapters on `train.csv`.
```bash
python finetune.py
# Options:
# --model      Qwen/Qwen2.5-Coder-3B-Instruct   (default)
# --epochs     10                                 (default)
# --batch_size 6                                  (reduce if out of memory)
```

### Benchmark all models — baseline
```bash
python model_comparison.py
```

### Benchmark all models — with In-Context Learning (+~19% accuracy)
```bash
python model_comparison.py --icl
```

### Benchmark a specific subset of models
```bash
python model_comparison.py --models "Qwen/Qwen2.5-Coder-7B-Instruct,deepseek-ai/deepseek-coder-6.7b-instruct"
```

### Benchmark a fine-tuned model
```bash
python model_comparison.py --finetuned results/finetune/final --ft_name my-model
# Add --icl to also test it with ICL prompting
```

### Compare evaluation heuristics
```bash
python feh_comparison.py
# Automatically uses exec_mxbai if Docker + icalfa are available
# Automatically uses exec_ollama if Ollama is also running
```

### Generate architecture diagram
```bash
python architecture.py
```

---

## Models Tested

| Family | Models | Params |
|--------|--------|--------|
| Qwen (Alibaba) | Qwen2.5-Coder-Instruct | 0.5B, 1.5B, 3B, 7B |
| DeepSeek (DeepSeek AI) | DeepSeek-Coder-Instruct | 6.7B |
| DeepSeek (DeepSeek AI) | DeepSeek-Coder-V2-Lite-Instruct | 16B (MoE) |

> **Why these models?**  
> All models are fully open (no HuggingFace gating, no approval needed) and code/command-tuned, making them well-suited for NL→Bash.  
> The Qwen family covers a 0.5B–7B size progression to study how model size affects performance.  
> DeepSeek-Coder-6.7B serves as a same-size competitor to Qwen-7B.  
> DeepSeek-Coder-V2-Lite (16B MoE) tests whether a significantly larger model justifies the hardware cost.

---

## Output Plots

Six plots are generated automatically after benchmarking, saved to `results/model_comparison/`:

| File | Description |
|------|-------------|
| `model_accuracy.png` | Accuracy per model (bar chart) |
| `model_latency.png` | Avg and P95 inference latency per model |
| `accuracy_vs_latency.png` | Accuracy vs speed tradeoff (scatter) |
| `family_comparison.png` | Average accuracy per model family with std deviation |
| `accuracy_vs_size.png` | How accuracy scales with model size in billions of parameters |
| `radar_comparison.png` | Radar chart combining accuracy, speed, and P95 stability |

A LaTeX-formatted results table is also saved to `results/model_comparison/results_table.tex` for direct use in your paper.

---

## Evaluation Heuristics (FEH)

| Heuristic | Accuracy | Requirements |
|-----------|----------|--------------|
| `bleu` | ~70% | nltk |
| `tfidf` | ~72% | scikit-learn |
| `mxbai_embed` | ~85% | sentence-transformers |
| `exec_mxbai` | ~90% | Docker + icalfa |
| `exec_ollama` | ~90% | Docker + icalfa + Ollama |

The default fallback is `mxbai_embed` when Docker is not available.

---

## Hardware Notes

| Models | Minimum VRAM |
|--------|-------------|
| Qwen2.5-Coder 0.5B – 3B | 8 GB |
| Qwen2.5-Coder 7B + DeepSeek-Coder 6.7B | 16 GB |
| DeepSeek-Coder-V2-Lite 16B (MoE) | 20–24 GB (or use `load_in_4bit`) |

> If you run out of memory on V2-Lite, add `--load_in_4bit` or reduce the model list with `--models`.