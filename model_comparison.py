import os, csv, re, json, time, random, argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm
from tabulate import tabulate
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict


SEED = 123
torch.manual_seed(SEED)
random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── icalfa (Docker-based evaluation — requires Docker + pip install icalfa) ───
try:
    import icalfa
    HAS_ICALFA = True
    print("[FEH] icalfa detected → using Docker execution evaluation")
except ImportError:
    HAS_ICALFA = False
    print("[FEH] icalfa not found → falling back to mxbai-embed similarity")

# ── ICL examples (25 representative pairs, same as ALFA paper) ───────────────
ICL_EXAMPLES = [
    ("Show logged-in users info", "w"),
    ("Print the contents of xx.sh", "cat xx.sh"),
    ("Change owner to root and group to www-data of /foobar/test_file", "chown root:www-data /foobar/test_file"),
    ("delete all the text files in the current folder", "find . -type f -name '*.txt' -delete"),
    ("find all the files in the /path folder and delete them", "find /path -type f -delete"),
    ("Print the exit status of the last executed command", "echo $?"),
    ("Display a tree of processes", "pstree"),
    ("Display information about all CPUs", "lscpu"),
    ("Make an HTTPS GET request to example.com and dump the contents in stdout", "curl https://example.com"),
    ("Display system memory", "free"),
    ("List all files, including hidden files", "ls -a"),
    ("Print a sequence from 1 to 10", "seq 10"),
    ("Get the properties of all the user limits", "ulimit -a"),
    ("List the name and status of all services", "service --status-all"),
    ("Display a calendar for the current month", "cal"),
    ("Show the environment", "env"),
    ("create directory TestProject", "mkdir TestProject"),
    ("Query the default name server for the IP address of example.com", "nslookup example.com"),
    ("Print Hello World", "echo 'Hello World'"),
    ("List all bound commands and their hotkeys", "bind -p"),
    ("Display the openssl version", "openssl version"),
    ("Print current time, uptime, number of logged-in users", "uptime"),
    ("Print file system disk space usage", "df"),
    ("List all configuration values available", "getconf -a"),
    ("Delete empty folder nonsense_dir", "rmdir nonsense_dir"),
]

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Your task is to translate a natural language instruction to a Bash command. "
    "You will receive an instruction in English and output a Bash command that can "
    "be run in a Linux terminal."
)

def build_icl_prompt(nl_prompt: str) -> str:
    """Build a prompt with 25 in-context learning examples (same as ALFA paper)."""
    examples = "\n".join(f"{nl}\n{cmd}" for nl, cmd in ICL_EXAMPLES)
    return f"{examples}\n{nl_prompt}"

# ── Default models: Qwen2.5-Coder family + DeepSeek-Coder ────────────────────
DEFAULT_MODELS = [
    # Qwen2.5-Coder family (Alibaba) — size progression 0.5B → 7B
    "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    # DeepSeek-Coder family — strong NL→Bash competitors
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
]


# =============================================================================
# MODEL FAMILY DETECTION
# =============================================================================

def model_family(model_name: str) -> str:
    """Returns 'qwen', 'deepseek', or 'other'."""
    name_lower = model_name.lower()
    if "qwen"     in name_lower: return "qwen"
    if "deepseek" in name_lower: return "deepseek"
    return "other"


def model_color(name: str) -> str:
    fam = model_family(name)
    if fam == "qwen":     return "#8E24AA"   # purple
    if fam == "deepseek": return "#00897B"   # teal
    return "#FB8C00"                          # orange (fine-tuned / other)


# ── FEH: mxbai-embed (fallback when icalfa unavailable) ──────────────────────
_embed_model = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        print("[FEH] Loading mxbai-embed-large-v1 ...")
        _embed_model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")
    return _embed_model

def _mxbai_submit(ground_truth_cmd: str, model_cmd: str, threshold: float = 0.75) -> int:
    try:
        from sentence_transformers.util import cos_sim
        m    = get_embed_model()
        embs = m.encode([ground_truth_cmd, model_cmd])
        return 1 if cos_sim(embs[0], embs[1]).item() >= threshold else 0
    except Exception as e:
        print(f"  [WARN] mxbai FEH error: {e}")
        return 0

def submit_command(ground_truth_cmd: str, model_cmd: str, threshold: float = 0.75) -> int:
    """
    Evaluate functional equivalence.
    - Uses icalfa (Docker execution + mxbai-embed) if available  → ~90% accuracy
    - Falls back to mxbai-embed string similarity                → ~85% accuracy
    """
    if HAS_ICALFA:
        try:
            return icalfa.submit_command(
                ground_truth_cmd=ground_truth_cmd,
                model_cmd=model_cmd,
                eval_mode="embed",
                eval_param=threshold,
            )
        except Exception as e:
            print(f"  [WARN] icalfa error: {e} → falling back to mxbai-embed")
    return _mxbai_submit(ground_truth_cmd, model_cmd, threshold)


# =============================================================================
# INFERENCE
# =============================================================================

def parse_bash(text: str) -> str:
    patterns = [
        r"```bash\s*(.*?)\s*```",
        r"```(.*?)```",
        r"`(.*?)`",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
    return text.strip()


def transformers_completion(prompt: str, system_prompt: str,
                             model, tokenizer, family: str = "other") -> str:

    tokenizer.pad_token = tokenizer.eos_token

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": prompt},
    ]
    tokens = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    ).to(model.device)

    attention_mask = torch.ones_like(tokens)

    gen_kwargs = dict(
        attention_mask=attention_mask,
        max_new_tokens=100,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )

    if family in ("qwen", "deepseek"):
        # Qwen and DeepSeek both use eos_token cleanly — no special terminator needed
        outputs = model.generate(tokens, **gen_kwargs)
    else:
        # Other / legacy fallback
        terminators = [tokenizer.eos_token_id]
        eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot:
            terminators.append(eot)
        outputs = model.generate(
            tokens,
            **gen_kwargs,
            eos_token_id=terminators,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = outputs[0][tokens.shape[-1]:]
    return tokenizer.decode(response, skip_special_tokens=True)


# =============================================================================
# LOAD LOCAL DATASET
# =============================================================================

def load_test_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("nl") and row.get("bash"):
                rows.append(row)
    return rows


# =============================================================================
# BENCHMARK
# =============================================================================

def benchmark(model_name: str, dataset: list[dict],
              results_dir: str = "results/model_comparison",
              finetuned_path: str | None = None,
              use_icl: bool = False):

    os.makedirs(results_dir, exist_ok=True)
    filename     = model_name.split("/")[-1] + ("_icl" if use_icl else "")
    results_file = os.path.join(results_dir, f"{filename}.csv")
    family       = model_family(model_name)

    if os.path.exists(results_file):
        print(f"  {results_file} already exists → skip")
        return

    print(f"\n  Loading model: {model_name}  [family: {family}]")

    # DeepSeek-Coder-V2-Lite uses MoE architecture → needs trust_remote_code
    needs_remote = ("deepseek-coder-v2" in model_name.lower())

    tokenizer = AutoTokenizer.from_pretrained(
        finetuned_path if finetuned_path else model_name,
        clean_up_tokenization_spaces=False,
        trust_remote_code=needs_remote,
    )
    model_obj = AutoModelForCausalLM.from_pretrained(
        finetuned_path if finetuned_path else model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=needs_remote,
    )

    # LoRA merge if fine-tuned
    try:
        if finetuned_path:
            from peft import PeftModel
            import json as _json
            adapter_cfg = os.path.join(finetuned_path, "adapter_config.json")
            if os.path.exists(adapter_cfg):
                base_id = _json.load(open(adapter_cfg))["base_model_name_or_path"]
                base    = AutoModelForCausalLM.from_pretrained(
                    base_id, device_map="auto", torch_dtype=torch.bfloat16,
                    trust_remote_code=needs_remote)
                model_obj = PeftModel.from_pretrained(base, finetuned_path)
                model_obj = model_obj.merge_and_unload()
                print(f"  LoRA merged from {finetuned_path}")
    except Exception as e:
        print(f"  [WARN] LoRA merge: {e}")

    model_obj.eval()
    latencies = []

    with open(results_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "ground_truth_command",
                         "model_command", "correct", "latency_ms"])

        for row in tqdm(dataset, desc=filename, ncols=80):
            prompt       = row["nl"]
            ground_truth = row["bash"]
            inference_prompt = build_icl_prompt(prompt) if use_icl else prompt

            t0 = time.perf_counter()
            response = transformers_completion(
                inference_prompt, SYSTEM_PROMPT, model_obj, tokenizer, family=family)
            lat = (time.perf_counter() - t0) * 1000
            latencies.append(lat)

            model_command = parse_bash(response)
            correct       = submit_command(ground_truth, model_command)

            writer.writerow([prompt, ground_truth, model_command,
                             correct, round(lat, 2)])

    lat_mean = np.mean(latencies)
    lat_p50  = np.percentile(latencies, 50)
    lat_p95  = np.percentile(latencies, 95)
    print(f"  Latency: mean={lat_mean:.0f}ms  P50={lat_p50:.0f}ms  P95={lat_p95:.0f}ms")


# =============================================================================
# COMPUTE RESULTS
# =============================================================================

def compute_results(results_dir: str, model_names: list[str]) -> list[list]:

    results = [["Model", "Family", "Params", "Accuracy", "Avg Latency (ms)", "P50 (ms)", "P95 (ms)"]]

    PARAM_MAP = {
        "qwen2.5-coder-0.5b": "0.5B",
        "qwen2.5-coder-1.5b": "1.5B",
        "qwen2.5-coder-3b":   "3B",
        "qwen2.5-coder-7b":   "7B",
        "deepseek-coder-6.7b":"6.7B",
        "deepseek-coder-v2":  "16B",
    }

    for model_name in model_names:
        filename     = model_name.split("/")[-1]
        results_file = os.path.join(results_dir, f"{filename}.csv")
        if not os.path.exists(results_file):
            continue

        correct   = 0
        total     = 0
        latencies = []

        with open(results_file) as f:
            for i, row in enumerate(csv.reader(f)):
                if i == 0:
                    continue
                try:
                    if row[3] == "1":
                        correct += 1
                    total += 1
                    if len(row) > 4:
                        latencies.append(float(row[4]))
                except (IndexError, ValueError):
                    pass

        acc      = correct / total if total else 0
        lat_mean = np.mean(latencies)  if latencies else 0
        lat_p50  = np.percentile(latencies, 50) if latencies else 0
        lat_p95  = np.percentile(latencies, 95) if latencies else 0
        family   = model_family(model_name).upper()

        params = "?"
        for key, val in PARAM_MAP.items():
            if key in filename.lower():
                params = val
                break

        results.append([
            model_name,
            family,
            params,
            f"{acc:.2f}",
            f"{lat_mean:.0f}",
            f"{lat_p50:.0f}",
            f"{lat_p95:.0f}",
        ])

    return results


# =============================================================================
# PLOTS  (6 plots total — article-ready)
# =============================================================================

def plot_model_comparison(results: list[list], output_dir: str = "results/model_comparison"):
    if len(results) <= 1:
        return

    os.makedirs(output_dir, exist_ok=True)

    names  = [r[0].split("/")[-1] for r in results[1:]]
    params = [r[2] for r in results[1:]]
    accs   = [float(r[3]) for r in results[1:]]
    lats   = [float(r[4]) for r in results[1:]]
    p95s   = [float(r[6]) for r in results[1:]]
    colors = [model_color(r[0]) for r in results[1:]]

    legend_patches = [
        mpatches.Patch(color="#8E24AA", label="Qwen2.5-Coder (Alibaba)"),
        mpatches.Patch(color="#00897B", label="DeepSeek-Coder (DeepSeek AI)"),
        mpatches.Patch(color="#FB8C00", label="Fine-tuned"),
    ]

    short_names = [f"{n.split('-Instruct')[0]}\n({p})" for n, p in zip(names, params)]

    # ── Plot 1: Accuracy bar chart ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(10, len(names)*1.6), 5.5))
    bars = ax.bar(short_names, accs, color=colors, edgecolor="white",
                  linewidth=1.4, width=0.55)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.008,
                f"{v:.2f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")
    ax.set_ylim(0, min(1.1, max(accs)+0.20))
    ax.set_ylabel("Accuracy (mxbai-embed FEH, threshold=0.75)", fontsize=11)
    ax.set_title("NL→Bash Model Accuracy Comparison\n(Qwen2.5-Coder · DeepSeek-Coder)",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(fontsize=9)
    fig.tight_layout()
    p1 = os.path.join(output_dir, "model_accuracy.png")
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Plot] {p1}")

    # ── Plot 2: Latency avg + P95 ─────────────────────────────────────────────
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(names)*1.6), 5))
    ax.bar(x - w/2, lats, w, color="#42A5F5", label="Avg latency", edgecolor="white")
    ax.bar(x + w/2, p95s, w, color="#EF5350", label="P95 latency", edgecolor="white", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Latency (ms / request)", fontsize=11)
    ax.set_title("Inference Latency per Model", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p2 = os.path.join(output_dir, "model_latency.png")
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p2}")

    # ── Plot 3: Accuracy vs Latency scatter ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, acc, lat, c, p in zip(names, accs, lats, colors, params):
        ax.scatter(lat, acc, color=c, s=140, zorder=5,
                   edgecolors="white", linewidths=1.0)
        ax.annotate(f"{name.split('-Instruct')[0]}\n({p})",
                    (lat, acc), textcoords="offset points",
                    xytext=(7, 5), fontsize=7.5, color="#333")
    ax.set_xlabel("Avg Latency (ms)", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Accuracy vs Inference Latency\n(Qwen2.5-Coder · DeepSeek-Coder)",
                 fontsize=13, fontweight="bold")
    ax.legend(handles=legend_patches, fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p3 = os.path.join(output_dir, "accuracy_vs_latency.png")
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p3}")

    # ── Plot 4: Avg accuracy by family ────────────────────────────────────────
    family_accs = defaultdict(list)
    for r in results[1:]:
        fam = model_family(r[0])
        family_accs[fam].append(float(r[3]))

    fam_names  = list(family_accs.keys())
    fam_means  = [np.mean(v) for v in family_accs.values()]
    fam_stds   = [np.std(v)  for v in family_accs.values()]
    fam_colors = [model_color(n) for n in fam_names]
    fam_labels = [f.upper() for f in fam_names]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(fam_labels, fam_means, color=fam_colors,
                  yerr=fam_stds, capsize=6,
                  edgecolor="white", linewidth=1.4, width=0.45)
    for bar, v in zip(bars, fam_means):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.012,
                f"{v:.2f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold")
    ax.set_ylim(0, min(1.1, max(fam_means)+0.25))
    ax.set_ylabel("Avg Accuracy (± std)", fontsize=11)
    ax.set_title("Average Accuracy by Model Family", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p4 = os.path.join(output_dir, "family_comparison.png")
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p4}")

    # ── Plot 5 (NEW): Accuracy vs Model Size line plot ────────────────────────
    PARAM_FLOAT = {
        "0.5B": 0.5, "1.5B": 1.5, "3B": 3.0,
        "6.7B": 6.7, "7B": 7.0,   "16B": 16.0,
    }
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for fam in sorted(set(model_family(r[0]) for r in results[1:])):
        fam_rows = [r for r in results[1:] if model_family(r[0]) == fam]
        pairs = [(PARAM_FLOAT.get(r[2]), float(r[3])) for r in fam_rows
                 if r[2] in PARAM_FLOAT]
        if not pairs:
            continue
        pairs.sort()
        xs, ys = zip(*pairs)
        col = model_color(fam_rows[0][0])
        ax.plot(xs, ys, "o-", color=col, linewidth=2.2, markersize=9,
                label=f"{fam.upper()} family", zorder=4)
        for x, y in zip(xs, ys):
            ax.annotate(f"{x}B", (x, y), textcoords="offset points",
                        xytext=(5, 7), fontsize=8.5, color=col)
    ax.set_xlabel("Model Size (B parameters)", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Accuracy vs Model Size\n(Qwen2.5-Coder · DeepSeek-Coder)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p5 = os.path.join(output_dir, "accuracy_vs_size.png")
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p5}")

    # ── Plot 6 (NEW): Radar / Spider chart — article-quality ─────────────────
    max_lat = max(lats) if lats else 1
    max_p95 = max(p95s) if p95s else 1
    lat_scores = [1 - (l / max_lat) for l in lats]
    p95_scores = [1 - (p / max_p95) for p in p95s]

    categories = ["Accuracy", "Speed\n(inv. latency)", "P95\nStability"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_facecolor("#FAFAFA")

    for name, acc, lat_s, p95_s, c in zip(names, accs, lat_scores, p95_scores, colors):
        values = [acc, lat_s, p95_s] + [acc]   # close the polygon
        label  = name.split("-Instruct")[0]
        ax.plot(angles, values, "o-", linewidth=1.8, color=c, alpha=0.85, label=label)
        ax.fill(angles, values, color=c, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="#888")
    ax.grid(color="#CCCCCC", linestyle="--", linewidth=0.8)
    ax.set_title("Model Comparison Radar\n(Accuracy · Speed · P95 Stability)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    p6 = os.path.join(output_dir, "radar_comparison.png")
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p6}")

    print(f"\n[Plots] All 6 saved to: {output_dir}/")
    print("  model_accuracy.png       — bar chart: accuracy per model")
    print("  model_latency.png        — bar chart: avg + P95 latency")
    print("  accuracy_vs_latency.png  — scatter:   accuracy vs speed tradeoff")
    print("  family_comparison.png    — bar chart: avg accuracy per family (± std)")
    print("  accuracy_vs_size.png     — line plot: accuracy scaling with model size")
    print("  radar_comparison.png     — radar:     accuracy + speed + stability")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NL2SH Model Comparison — Qwen2.5-Coder vs DeepSeek-Coder"
    )
    parser.add_argument("--test",        default="test.csv")
    parser.add_argument("--results_dir", default="results/model_comparison")
    parser.add_argument("--models",      default=None,
                        help="Comma-separated model IDs (default: full list)")
    parser.add_argument("--finetuned",   default=None,
                        help="Path to local fine-tuned model")
    parser.add_argument("--ft_name",     default="fine-tuned",
                        help="Display name for the fine-tuned model")
    parser.add_argument("--icl",         action="store_true",
                        help="Enable in-context learning (25-shot prompt, +~19%% accuracy)")
    args = parser.parse_args()

    if args.models:
        model_list = [m.strip() for m in args.models.split(",")]
    else:
        model_list = DEFAULT_MODELS.copy()

    if args.finetuned:
        model_list.append(args.ft_name)

    dataset = load_test_csv(args.test)
    print(f"\nTest dataset : {len(dataset)} pairs")
    print(f"Models       : {model_list}")
    print(f"ICL          : {'enabled (25-shot)' if args.icl else 'disabled'}")
    print(f"Evaluator    : {'icalfa (Docker exec + mxbai)' if HAS_ICALFA else 'mxbai-embed (fallback)'}\n")

    for model_name in model_list:
        ft_path = args.finetuned if model_name == args.ft_name else None
        benchmark(model_name, dataset, args.results_dir,
                  finetuned_path=ft_path, use_icl=args.icl)
        torch.cuda.empty_cache()

    results = compute_results(args.results_dir, model_list)
    print("\n" + tabulate(results, headers="firstrow", tablefmt="grid"))

    # Save LaTeX table
    latex = tabulate(results, headers="firstrow", tablefmt="latex")
    with open(os.path.join(args.results_dir, "results_table.tex"), "w") as f:
        f.write(latex)
    print(f"\nLaTeX table: {args.results_dir}/results_table.tex")

    plot_model_comparison(results, args.results_dir)