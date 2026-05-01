import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Palette ───────────────────────────────────────────────────────────────────
C = {
    "data_bg":    "#E3F2FD", "data_bd":    "#1565C0",
    "finetune_bg":"#E8F5E9", "finetune_bd":"#2E7D32",
    "feh_bg":     "#FFF8E1", "feh_bd":     "#F57F17",
    "eval_bg":    "#F3E5F5", "eval_bd":    "#6A1B9A",
    "io_bg":      "#FFEBEE", "io_bd":      "#B71C1C",
    "out_bg":     "#E0F7FA", "out_bd":     "#006064",
    "arrow":      "#455A64",
}

def box(ax, x, y, w, h, bg, bd, title, sub=None, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=bg, edgecolor=bd, linewidth=1.8, zorder=3))
    ty = y + h/2 + (0.012 if sub else 0)
    ax.text(x+w/2, ty, title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="#212121", zorder=4)
    if sub:
        ax.text(x+w/2, y+h/2-0.018, sub, ha="center", va="center",
                fontsize=7.2, color="#555", style="italic", zorder=4)

def arr(ax, x0, y0, x1, y1, lbl="", col=C["arrow"]):
    ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=13),
        zorder=5)
    if lbl:
        ax.text((x0+x1)/2+0.004, (y0+y1)/2+0.008, lbl,
                fontsize=7.5, color=col, ha="center", zorder=6)

fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")

# ── Titre ─────────────────────────────────────────────────────────────────────
ax.text(0.5, 0.968, "NL2SH System Architecture",
        ha="center", fontsize=15, fontweight="bold", color="#1A237E")
# ════════════════════════════════════════════════════════════════════════════
# COLONNE A  –  DONNÉES  (x 0.02 – 0.23)
# ════════════════════════════════════════════════════════════════════════════
ax.add_patch(FancyBboxPatch((0.02,0.58),0.21,0.35,
    boxstyle="round,pad=0.005,rounding_size=0.015",
    facecolor="#EBF3FB", edgecolor=C["data_bd"], linewidth=1.4, zorder=1))
ax.text(0.125,0.91,"① DONNÉES", ha="center", fontsize=10,
        fontweight="bold", color=C["data_bd"])

box(ax,0.035,0.845,0.18,0.05, C["data_bg"],C["data_bd"],
    "Dataset Train ",
    sub="40 939 paires  nl → bash")
box(ax,0.035,0.775,0.18,0.05, C["data_bg"],C["data_bd"],
    "Dataset Test ",
    sub="300 paires  nl → bash → bash2\navec difficulty score")
box(ax,0.035,0.600,0.18,0.055,C["data_bg"],C["data_bd"],
    "Format CSV",
    sub="train.csv : nl, bash\ntest.csv  : nl, bash, bash2, difficulty")

arr(ax,0.125,0.845,0.125,0.825)
arr(ax,0.125,0.775,0.125,0.655)

# ════════════════════════════════════════════════════════════════════════════
# COLONNE B  –  FINE-TUNING  (x 0.26 – 0.49)
# ════════════════════════════════════════════════════════════════════════════
ax.add_patch(FancyBboxPatch((0.26,0.40),0.22,0.53,
    boxstyle="round,pad=0.005,rounding_size=0.015",
    facecolor="#EBF5EB", edgecolor=C["finetune_bd"], linewidth=1.4, zorder=1))
ax.text(0.37,0.91,"② FINE-TUNING  (finetune.py)", ha="center", fontsize=10,
        fontweight="bold", color=C["finetune_bd"])

box(ax,0.275,0.845,0.19,0.05, C["finetune_bg"],C["finetune_bd"],
    "Modèle de base ",
    sub="Qwen2.5-Coder 0.5B/1.5B/3B/7B\nDeepSeek-Coder 6.7B / V2-Lite 16B")
box(ax,0.275,0.775,0.19,0.05, C["finetune_bg"],C["finetune_bd"],
    "LoRA (PEFT)",
    sub="rank=64  alpha=32  dropout=0.1\ntarget_modules='all-linear'")
box(ax,0.275,0.700,0.19,0.055,C["finetune_bg"],C["finetune_bd"],
    "Hyperparamètres (papier)",
    sub="10 epochs · lr=1e-5 · batch=32·grad_acc=5\nmax_grad_norm=2 · bf16 · seed=123")
box(ax,0.275,0.620,0.19,0.055,C["finetune_bg"],C["finetune_bd"],
    "Chat Template",
    sub="system + user (nl) + assistant (bash)\ntokenize  max_length=150")
box(ax,0.275,0.415,0.19,0.055,C["finetune_bg"],C["finetune_bd"],
    "Logger local (remplace wandb)",
    sub="training_log.csv\ntraining_loss.png  learning_rate.png")

arr(ax,0.37,0.845,0.37,0.825)
arr(ax,0.37,0.775,0.37,0.755)
arr(ax,0.37,0.700,0.37,0.675)
arr(ax,0.37,0.620,0.37,0.470)

# ════════════════════════════════════════════════════════════════════════════
# COLONNE C  –  MODEL COMPARISON  (x 0.52 – 0.74)
# ════════════════════════════════════════════════════════════════════════════
ax.add_patch(FancyBboxPatch((0.52,0.40),0.22,0.53,
    boxstyle="round,pad=0.005,rounding_size=0.015",
    facecolor="#F8EBF8", edgecolor=C["eval_bd"], linewidth=1.4, zorder=1))
ax.text(0.63,0.91,"③ MODEL COMPARISON  (model_comparison.py)",
        ha="center", fontsize=10, fontweight="bold", color=C["eval_bd"])

box(ax,0.535,0.845,0.19,0.05, C["eval_bg"],C["eval_bd"],
    "Inference  (transformers_completion)",
    sub="baseline / ICL (--icl flag, 25-shot)\nmax_new_tokens=100  do_sample=False")
box(ax,0.535,0.775,0.19,0.05, C["eval_bg"],C["eval_bd"],
    "parse_bash()",
    sub="extrait la commande Bash\n(supprime markdown ```bash```)")
box(ax,0.535,0.700,0.19,0.055,C["eval_bg"],C["eval_bd"],
    "FEH  (icalfa / mxbai fallback)",
    sub="icalfa exec+mxbai  ~90% acc\nmxbai-embed fallback  ~85% acc")
box(ax,0.535,0.620,0.19,0.055,C["eval_bg"],C["eval_bd"],
    "CSV résultats",
    sub="model_results/<model>.csv\nprompt · gt · predicted · correct · latency")
box(ax,0.535,0.415,0.19,0.055,C["eval_bg"],C["eval_bd"],
    "Tableau LaTeX + Plots",
    sub="model_accuracy.png\nmodel_latency.png · accuracy_vs_latency.png")

arr(ax,0.63,0.845,0.63,0.825)
arr(ax,0.63,0.775,0.63,0.755)
arr(ax,0.63,0.700,0.63,0.675)
arr(ax,0.63,0.620,0.63,0.470)

# ════════════════════════════════════════════════════════════════════════════
# COLONNE D  –  FEH COMPARISON  (x 0.77 – 0.98)
# ════════════════════════════════════════════════════════════════════════════
ax.add_patch(FancyBboxPatch((0.77,0.40),0.21,0.53,
    boxstyle="round,pad=0.005,rounding_size=0.015",
    facecolor="#FFFDE7", edgecolor=C["feh_bd"], linewidth=1.4, zorder=1))
ax.text(0.875,0.91,"④ FEH COMPARISON  (feh_comparison.py)",
        ha="center", fontsize=10, fontweight="bold", color=C["feh_bd"])

box(ax,0.785,0.845,0.18,0.05, C["feh_bg"],C["feh_bd"],
    "Dataset 600 paires",
    sub="300 équivalentes (bash, bash2)\n300 non-équiv. (rotation +10)")
box(ax,0.785,0.775,0.18,0.05, C["feh_bg"],C["feh_bd"],
    "Static FEHs",
    sub="bleu · tfidf · mxbai_embed\nnl2cmd (IBM/clai)")
box(ax,0.785,0.700,0.18,0.055,C["feh_bg"],C["feh_bd"],
    "Exec FEHs  (Docker + icalfa)",
    sub="exec_mxbai  ~90% acc\nexec_ollama (Ollama)  ~free GPT-4")
box(ax,0.785,0.620,0.18,0.055,C["feh_bg"],C["feh_bd"],
    "Métriques TP/FP/TN/FN",
    sub="Precision · Recall · F1 · Accuracy\nfeh_metrics.json")
box(ax,0.785,0.415,0.18,0.055,C["feh_bg"],C["feh_bd"],
    "Plots FEH",
    sub="feh_comparison.png\nfeh_accuracy.png")

arr(ax,0.875,0.845,0.875,0.825)
arr(ax,0.875,0.775,0.875,0.755)
arr(ax,0.875,0.700,0.875,0.675)
arr(ax,0.875,0.620,0.875,0.470)

# ════════════════════════════════════════════════════════════════════════════
# SECTION BAS  
# ════════════════════════════════════════════════════════════════════════════
ax.add_patch(FancyBboxPatch((0.02,0.05),0.96,0.31,
    boxstyle="round,pad=0.005,rounding_size=0.015",
    facecolor="#FAFAFA", edgecolor="#BDBDBD", linewidth=1.2, zorder=1))
ax.text(0.5,0.345," PIPELINE D'INFÉRENCE (model_comparison.py)",
        ha="center", fontsize=10, fontweight="bold", color="#37474F")

box(ax,0.03,0.22,0.14,0.09, C["io_bg"],C["io_bd"],
    "Entrée NL", sub='"List files modified\nin the last hour"', fs=9.5)
box(ax,0.20,0.22,0.14,0.09, C["finetune_bg"],C["finetune_bd"],
    "Chat Template", sub="system + user\napply_chat_template()", fs=9)
box(ax,0.37,0.22,0.14,0.09, C["finetune_bg"],C["finetune_bd"],
    "LLM Fine-tuné", sub="model.generate()\nmax_new_tokens=100", fs=9)
box(ax,0.54,0.22,0.14,0.09, C["eval_bg"],C["eval_bd"],
    "parse_bash()", sub="strip markdown\nextrait la commande", fs=9)
box(ax,0.71,0.22,0.14,0.09, C["feh_bg"],C["feh_bd"],
    "FEH (icalfa/mxbai)", sub="exec+mxbai ~90%\nor mxbai fallback", fs=9)
box(ax,0.845,0.22,0.13,0.09, C["out_bg"],C["out_bd"],
    "Commande Bash", sub='find . -mmin -60\n-type f', fs=10)

arr(ax,0.170,0.265,0.200,0.265)
arr(ax,0.340,0.265,0.370,0.265)
arr(ax,0.510,0.265,0.540,0.265)
arr(ax,0.680,0.265,0.710,0.265)
arr(ax,0.850,0.265,0.845,0.265)

ax.text(0.5,0.085,
        " Les commandes générées doivent être vérifiées avant exécution — "
        "tester dans un environnement sandboxé (Docker/VM)",
        ha="center", fontsize=8, color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE",
                  edgecolor="#EF9A9A", linewidth=1))

# ── Flèches données → modules ─────────────────────────────────────────────────
arr(ax,0.230,0.73, 0.275,0.73, "train.csv", col=C["finetune_bd"])
arr(ax,0.230,0.78, 0.535,0.78, "test.csv",  col=C["eval_bd"])
arr(ax,0.230,0.76, 0.785,0.76, "test.csv",  col=C["feh_bd"])

# ── Légende ───────────────────────────────────────────────────────────────────
legend_data = [
    (C["data_bg"],    C["data_bd"],     "Données"),
    (C["finetune_bg"],C["finetune_bd"], "Fine-Tuning"),
    (C["eval_bg"],    C["eval_bd"],     "Model Comparison"),
    (C["feh_bg"],     C["feh_bd"],      "FEH Comparison"),
]
for i,(bg,bd,lbl) in enumerate(legend_data):
    xb = 0.02 + i*0.24
    ax.add_patch(FancyBboxPatch((xb,0.012),0.014,0.022,
        boxstyle="round,pad=0.002,rounding_size=0.004",
        facecolor=bg, edgecolor=bd, linewidth=1.2, zorder=4))
    ax.text(xb+0.018,0.023, lbl, va="center", fontsize=8.5,
            color="#333", zorder=5)

fig.tight_layout(rect=[0,0,1,1])
fig.patch.set_facecolor("white")
out = "/home/claude/nl2sh/architecture.png"
fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
print(f"Sauvegardé : {out}")
plt.close(fig)