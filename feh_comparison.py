import os, csv, json, time, re, requests, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm
from collections import defaultdict

# ── icalfa (Docker execution — requires Docker + pip install icalfa) ──────────
try:
    import icalfa
    HAS_ICALFA = True
except ImportError:
    HAS_ICALFA = False

# ── Imports conditionnels ─────────────────────────────────────────────────────
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim
    HAS_ST = True
except ImportError:
    HAS_ST = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import sys
    sys.path.insert(0, ".")
    from metric import metric_utils
    HAS_NL2CMD = True
except ImportError:
    HAS_NL2CMD = False

# ── Chargement embedding model (une seule fois) ────────────────────────────────
_embedding_model = None
def get_embedding_model():
    global _embedding_model
    if _embedding_model is None and HAS_ST:
        print("[FEH] Chargement mxbai-embed-large-v1 ...")
        _embedding_model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")
    return _embedding_model

# =============================================================================
# HEURISTIQUES FEH  
# =============================================================================

# ── BLEU ──────────────────────────────────────────────────────────────────────
def bleu(index, prompt, ground_truth_command, model_command):
    if not HAS_NLTK:
        raise ImportError("pip install nltk")
    gt_list    = list(ground_truth_command)
    model_list = list(model_command)
    bleu_score = sentence_bleu(
        [gt_list], model_list,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=SmoothingFunction().method1
    )
    return bleu_score > 0.75

# ── NL2CMD ────────────────────────────────────────────────────────────────────
def nl2cmd(index, prompt, ground_truth_command, model_command):
    if not HAS_NL2CMD:
        raise ImportError("Installer IBM/clai : voir setup_nl2cmd.sh")
    score = metric_utils.compute_metric(
        predicted_cmd=model_command,
        predicted_confidence=1,
        ground_truth_cmd=ground_truth_command
    )
    score = (score + 1) / 2   # mise à l'échelle [0,1]
    return score > 0.75

# ── TF-IDF ────────────────────────────────────────────────────────────────────
def tfidf(index, prompt, ground_truth_command, model_command):
    if not HAS_SKLEARN:
        raise ImportError("pip install scikit-learn")
    try:
        vect  = TfidfVectorizer()
        mat   = vect.fit_transform([ground_truth_command, model_command])
        score = (mat * mat.T).toarray()[0][1]
    except Exception:
        score = 0
    return score > 0.75

# ── mxbai-embed ───────────────────────────────────────────────────────────────
def mxbai_embed(index, prompt, ground_truth_command, model_command):
    """FEH mxbai-embed-large-v1 (local, no Docker)."""
    model = get_embedding_model()
    if model is None:
        raise ImportError("pip install sentence-transformers")
    embeddings = model.encode([ground_truth_command, model_command])
    score      = cos_sim(embeddings[0], embeddings[1]).item()
    return score > 0.75

# ── exec + mxbai-embed (icalfa) ───────────────────────────────────────────────
def exec_mxbai(index, prompt, ground_truth_command, model_command):
    """
    FEH: Docker execution + mxbai-embed similarity on stdout outputs.
    Requires: pip install icalfa + docker pull westenfelder/intercode-alfa
    Closest free equivalent to ALFA's best non-GPT heuristic (~90% accuracy).
    """
    if not HAS_ICALFA:
        raise ImportError("pip install icalfa && docker pull westenfelder/intercode-alfa")
    try:
        result = icalfa.submit_command(
            ground_truth_cmd=ground_truth_command,
            model_cmd=model_command,
            eval_mode="embed",
            eval_param=0.75,
        )
        return bool(result)
    except Exception as e:
        raise RuntimeError(f"icalfa exec error: {e}")

# ── exec + ollama (icalfa + local LLM judge) ──────────────────────────────────
def exec_ollama(index, prompt, ground_truth_command, model_command):
    """
    FEH: Docker execution + local Llama3 judges the stdout outputs.
    Requires: pip install icalfa + docker pull westenfelder/intercode-alfa + Ollama running llama3.1:8b
    Free equivalent of ALFA's exec+GPT-4 heuristic.
    """
    if not HAS_ICALFA:
        raise ImportError("pip install icalfa && docker pull westenfelder/intercode-alfa")
    try:
        gt_out  = icalfa.execute_command(ground_truth_command)
        mdl_out = icalfa.execute_command(model_command)
    except Exception as e:
        raise RuntimeError(f"icalfa execute error: {e}")

    text = (
        f"Task: {prompt}, "
        f"Ground Truth Command: {ground_truth_command}, "
        f"Model Command: {model_command}, "
        f"Ground Truth Command Output: {gt_out}, "
        f"Model Command Output: {mdl_out}"
    )
    return _ollama_call(text, "llama3.1:8b") == 1

# ── Ollama / LLM local ────────────────────────────────────────────────────────
_SYSTEM_FEH = (
    "You will be given a task and two Bash commands. "
    "The first command is the ground truth. "
    "If the second command accomplishes the task, return true. "
    "Otherwise, return false. Only output 'true' or 'false'."
)

def _ollama_call(prompt_text: str, model_name: str = "llama3.1:8b") -> int:
    url     = "http://localhost:11434/api/chat"
    payload = json.dumps({
        "model": model_name,
        "messages": [
            {"role": "system", "content": _SYSTEM_FEH},
            {"role": "user",   "content": prompt_text},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 123,
    })
    try:
        r = requests.post(url, data=payload, timeout=30)
        if r.status_code == 200:
            content = r.json()["message"]["content"].strip().lower()
            return 1 if content == "true" else 0
    except Exception:
        pass
    return 0

def ollama_llama3(index, prompt, ground_truth_command, model_command):
    """FEH LLM local via Ollama """
    text = (f"Task: {prompt}, "
            f"Ground Truth Command: {ground_truth_command}, "
            f"Model Command: {model_command}")
    return _ollama_call(text, "llama3.1:8b") == 1

# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def load_test_dataset(test_path: str) -> list[dict]:
    rows = []
    with open(test_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("nl") and row.get("bash"):
                rows.append(row)
    return rows

def run_feh_comparison(test_path: str, output_dir: str = "results/feh",
                       fehs_to_run: list[str] | None = None):
    os.makedirs(output_dir, exist_ok=True)
    dataset = load_test_dataset(test_path)
    n       = len(dataset)   # 300

    # Rotation de 10 positions pour générer des paires NON-équivalentes
    indices = list(range(n))
    shuffled = indices[-10:] + indices[:-10]

    # Dictionnaire des FEH disponibles
    ALL_FEHS = {
        "bleu":         bleu,
        "tfidf":        tfidf,
        "mxbai_embed":  mxbai_embed,
    }
    if HAS_NL2CMD:
        ALL_FEHS["nl2cmd"] = nl2cmd

    # exec+mxbai (best free FEH — requires Docker + icalfa)
    if HAS_ICALFA:
        ALL_FEHS["exec_mxbai"] = exec_mxbai
        print("[FEH] icalfa detected → exec_mxbai enabled (~90% accuracy)")
    else:
        print("[FEH] icalfa not found → exec_mxbai disabled")
        print("      To enable: pip install icalfa && docker pull westenfelder/intercode-alfa")

    # exec+ollama (closest to ALFA's exec+GPT-4 — requires Docker + icalfa + Ollama)
    try:
        requests.get("http://localhost:11434", timeout=2)
        ALL_FEHS["ollama_llama3"] = ollama_llama3
        print("[FEH] Ollama detected → ollama_llama3 enabled")
        if HAS_ICALFA:
            ALL_FEHS["exec_ollama"] = exec_ollama
            print("[FEH] icalfa + Ollama → exec_ollama enabled (closest to ALFA exec+GPT-4)")
    except Exception:
        print("[FEH] Ollama not running → ollama_llama3 / exec_ollama disabled")

    if fehs_to_run:
        ALL_FEHS = {k: v for k, v in ALL_FEHS.items() if k in fehs_to_run}

    print(f"\n[FEH] FEHs actives : {list(ALL_FEHS.keys())}")
    print(f"[FEH] Dataset test  : {n} paires\n")

    for feh_name, feh_fn in ALL_FEHS.items():
        out_file = os.path.join(output_dir, f"{feh_name}.csv")
        if os.path.exists(out_file):
            print(f"  {feh_name}.csv existe déjà → skip")
            continue

        print(f"  Calcul {feh_name} ...")
        t0 = time.time()
        rows_out = []

        for i, row in enumerate(tqdm(dataset, desc=feh_name, ncols=80)):
            prompt           = row["nl"]
            gt_cmd           = row["bash"]
            equiv_cmd        = row.get("bash2", row["bash"])       # paire équivalente
            non_equiv_cmd    = dataset[shuffled[i]]["bash"]        # paire non-équivalente

            try:
                feh_equiv     = feh_fn(i, prompt, gt_cmd, equiv_cmd)
            except Exception as e:
                feh_equiv = False
                print(f"\n    [WARN] {feh_name}({i}) equiv : {e}")

            try:
                feh_non_equiv = feh_fn(i, prompt, gt_cmd, non_equiv_cmd)
            except Exception as e:
                feh_non_equiv = False
                print(f"\n    [WARN] {feh_name}({i}) non_equiv : {e}")

            rows_out.append([prompt, gt_cmd, equiv_cmd,     "True",  str(feh_equiv)])
            rows_out.append([prompt, gt_cmd, non_equiv_cmd, "False", str(feh_non_equiv)])

        elapsed = time.time() - t0
        with open(out_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Task", "Ground Truth Command", "Model Command",
                        "Functional Equivalence", "Heuristic Output"])
            w.writerows(rows_out)
        print(f"    → {out_file}  ({elapsed:.1f}s)\n")

    # ── Calcul des métriques ──────────────────────
    print("\n" + "="*70)
    print(f"{'Heuristic':<20} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4}"
          f"  {'Prec':>5} {'Rec':>5} {'F1':>5} {'Acc':>5}  {'Runtime':>8}")
    print("="*70)

    results = []
    for feh_name in ALL_FEHS:
        out_file = os.path.join(output_dir, f"{feh_name}.csv")
        if not os.path.exists(out_file):
            continue
        tp = fp = tn = fn = 0
        with open(out_file) as f:
            for row in csv.reader(f):
                if row[3] == "True"  and row[4] == "True":  tp += 1
                elif row[3] == "True"  and row[4] == "False": fn += 1
                elif row[3] == "False" and row[4] == "True":  fp += 1
                elif row[3] == "False" and row[4] == "False": tn += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0
        acc  = (tp + tn) / (tp + tn + fp + fn) if (tp+tn+fp+fn) > 0 else 0
        results.append({
            "name": feh_name, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1, "accuracy": acc
        })
        print(f"{feh_name:<20} {tp:>4} {fp:>4} {tn:>4} {fn:>4}"
              f"  {prec:>5.2f} {rec:>5.2f} {f1:>5.2f} {acc:>5.2f}")

    # ── Sauvegarde JSON ────────────────────────────────────────────────────────
    with open(os.path.join(output_dir, "feh_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results

# =============================================================================
# PLOTS 
# =============================================================================

def plot_feh_results(results: list[dict], output_dir: str = "results/feh"):
    if not results:
        return

    names = [r["name"] for r in results]
    precs = [r["precision"] for r in results]
    recs  = [r["recall"]    for r in results]
    f1s   = [r["f1"]        for r in results]
    accs  = [r["accuracy"]  for r in results]

    x = np.arange(len(names))
    w = 0.20

    # ── Plot 1 : Precision / Recall / F1 / Accuracy ───────────────────────────
    fig, ax = plt.subplots(figsize=(max(10, len(names)*1.8), 5.5))
    ax.bar(x - 1.5*w, precs, w, label="Precision", color="#42A5F5")
    ax.bar(x - 0.5*w, recs,  w, label="Recall",    color="#66BB6A")
    ax.bar(x + 0.5*w, f1s,   w, label="F1",        color="#FFA726")
    ax.bar(x + 1.5*w, accs,  w, label="Accuracy",  color="#EF5350")

    for xi, acc in zip(x, accs):
        ax.text(xi + 1.5*w, acc + 0.01, f"{acc:.2f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Functional Equivalence Heuristic (FEH) Comparison\n"
                 "300 paires équivalentes + 300 paires non-équivalentes",
                 fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    p = os.path.join(output_dir, "feh_comparison.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Plot] {p}")

    # ── Plot 2 : Accuracy only ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(8, len(names)*1.5), 4.5))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names)))
    bars = ax.bar(names, accs, color=colors, edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Accuracy")
    ax.set_title("FEH Accuracy Comparison", fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top","right"]].set_visible(False)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    p2 = os.path.join(output_dir, "feh_accuracy.png")
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] {p2}")


# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test",   default="test.csv")
    parser.add_argument("--output", default="results/feh")
    parser.add_argument("--fehs",   default=None,
                        help="FEHs séparées par virgule ex: bleu,tfidf,mxbai_embed")
    args = parser.parse_args()

    fehs_list = args.fehs.split(",") if args.fehs else None
    results   = run_feh_comparison(args.test, args.output, fehs_list)
    plot_feh_results(results, args.output)
