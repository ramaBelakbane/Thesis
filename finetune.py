import argparse, csv, json, os, random, time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

# ── Seed  ────────────────────────────────────────────────
SEED = 123
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

# ── Prompt système ──────────────────────────────────────
SYSTEM_PROMPT = (
    "Your task is to translate a natural language instruction to a Bash command. "
    "You will receive an instruction in English and output a Bash command that can "
    "be run in a Linux terminal."
)

MAX_LENGTH = 150   


# =============================================================================
# DÉTECTION DE FAMILLE DE MODÈLE
# =============================================================================

def model_family(model_name: str) -> str:
    """
    Retourne la famille du modèle : 'llama', 'qwen', 'phi', ou 'other'.
    Utilisé pour adapter le pad_token et d'autres comportements spécifiques.
    """
    name_lower = model_name.lower()
    if "llama" in name_lower:
        return "llama"
    if "qwen" in name_lower:
        return "qwen"
    if "phi" in name_lower:
        return "phi"
    return "other"


# =============================================================================
# CHARGEMENT DES DONNÉES
# =============================================================================

def load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            nl   = row.get("nl",   "").strip()
            bash = row.get("bash", "").strip()
            if nl and bash:
                rows.append({"nl": nl, "bash": bash})
    print(f"  Chargé : {len(rows):,} paires depuis {path}")
    return rows


# =============================================================================
# TEMPLATE 
# =============================================================================

def apply_chat_template(row: dict, tokenizer) -> dict:
    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": row["nl"]},
        {"role": "assistant", "content": row["bash"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=False,
    )
    return {"prompt": prompt}


def tokenize_rows(row: dict, tokenizer) -> dict:
    tokens = tokenizer(
        row["prompt"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    # Les tokens de padding ne contribuent pas à la loss
    tokens["labels"] = [
        -100 if t == tokenizer.pad_token_id else t
        for t in tokens["input_ids"]
    ]
    return tokens


# =============================================================================
# LOGGER LOCAL
# =============================================================================

class LocalLogger:

    def __init__(self, output_dir: str):
        self.log_file = os.path.join(output_dir, "training_log.csv")
        self._rows    = []
        os.makedirs(output_dir, exist_ok=True)
        with open(self.log_file, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "eval_loss",
                                    "learning_rate", "epoch", "elapsed_s"])
        self._t0 = time.time()

    def log(self, step: int, metrics: dict):
        row = {
            "step":        step,
            "loss":        metrics.get("loss",        ""),
            "eval_loss":   metrics.get("eval_loss",   ""),
            "learning_rate": metrics.get("learning_rate", ""),
            "epoch":       metrics.get("epoch",       ""),
            "elapsed_s":   round(time.time() - self._t0, 1),
        }
        self._rows.append(row)
        with open(self.log_file, "a", newline="") as f:
            csv.writer(f).writerow(list(row.values()))

    def save_plots(self, output_dir: str):
        if not self._rows:
            return

        steps       = [r["step"]      for r in self._rows if r["loss"] != ""]
        train_loss  = [float(r["loss"]) for r in self._rows if r["loss"] != ""]
        eval_steps  = [r["step"]      for r in self._rows if r["eval_loss"] != ""]
        eval_loss   = [float(r["eval_loss"]) for r in self._rows if r["eval_loss"] != ""]

        # ── Plot 1 : Training loss ────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if steps:
            ax.plot(steps, train_loss, color="#1E88E5", linewidth=1.8,
                    label="Train loss")
        if eval_steps:
            ax.plot(eval_steps, eval_loss, color="#E53935", linewidth=1.8,
                    linestyle="--", marker="o", markersize=4, label="Eval loss")
        ax.set_xlabel("Step",      fontsize=12)
        ax.set_ylabel("Loss",      fontsize=12)
        ax.set_title("Training & Evaluation Loss", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3, linestyle="--")
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout()
        p = os.path.join(output_dir, "training_loss.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Plot] {p}")

        # ── Plot 2 : Learning rate schedule ──────────────────────────────────
        lr_steps = [r["step"]               for r in self._rows if r["learning_rate"] != ""]
        lrs      = [float(r["learning_rate"]) for r in self._rows if r["learning_rate"] != ""]
        if lr_steps:
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.plot(lr_steps, lrs, color="#43A047", linewidth=1.8)
            ax.set_xlabel("Step",          fontsize=12)
            ax.set_ylabel("Learning Rate", fontsize=12)
            ax.set_title("Learning Rate Schedule", fontsize=13, fontweight="bold")
            ax.grid(alpha=0.3, linestyle="--")
            ax.spines[["top","right"]].set_visible(False)
            fig.tight_layout()
            p2 = os.path.join(output_dir, "learning_rate.png")
            fig.savefig(p2, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[Plot] {p2}")


# =============================================================================
# CALLBACK TRAINER  (pour logger à chaque step)
# =============================================================================

from transformers import TrainerCallback

class LoggingCallback(TrainerCallback):
    def __init__(self, logger: LocalLogger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.logger.log(state.global_step, logs)


# =============================================================================
# FINE-TUNING PRINCIPAL
# =============================================================================

def finetune(args):
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    logger = LocalLogger(output_dir)
    family = model_family(args.model)

    print(f"\n{'='*60}")
    print(f"  NL2SH Fine-Tuning")
    print(f"  Modèle  : {args.model}")
    print(f"  Famille : {family}")
    print(f"  Train   : {args.train}")
    print(f"  Test    : {args.test}")
    print(f"  Output  : {output_dir}")
    print(f"{'='*60}\n")

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    print("[1/5] Chargement tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        clean_up_tokenization_spaces=False,
    )

    # Gestion pad_token par famille
    if family == "llama":
        # Llama : pad token explicite (commentaire identique au papier)
        tokenizer.pad_token = '<|finetune_right_pad_id|>'
    elif family == "phi":
        # Phi-4-mini : utiliser le token de fin de séquence comme pad token
        # Phi-4-mini a son propre chat template et pad_token dans sa config,
        # mais on s'assure qu'il est défini explicitement.
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Phi-4-mini utilise "<|end|>" comme eos, ce qui est bien géré par
        # apply_chat_template nativement — aucun changement supplémentaire.
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Modèle ─────────────────────────────────────────────────────────────────
    print("[2/5] Chargement modèle ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        # Phi-4-mini nécessite trust_remote_code=True pour son architecture custom
        trust_remote_code=(family == "phi"),
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA (hyperparamètres identiques au papier pour les trois familles)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules="all-linear",
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Datasets ───────────────────────────────────────────────────────────────
    print("\n[3/5] Préparation des datasets ...")
    train_pairs = load_csv(args.train)
    test_pairs  = load_csv(args.test)

    def build_dataset(pairs):
        templated  = [apply_chat_template(p, tokenizer) for p in pairs]
        hf_dataset = Dataset.from_dict({"prompt": [t["prompt"] for t in templated]})
        hf_dataset = hf_dataset.map(
            lambda row: tokenize_rows(row, tokenizer),
            remove_columns=["prompt"],
            desc="Tokenisation",
        )
        return hf_dataset

    train_dataset = build_dataset(train_pairs)
    eval_dataset  = build_dataset(test_pairs)
    print(f"  Train tokenisé : {len(train_dataset):,}")
    print(f"  Eval  tokenisé : {len(eval_dataset):,}")

    # ── TrainingArguments  ───────────────────────────────
    print("\n[4/5] Configuration de l'entraînement ...")
    training_args = TrainingArguments(
        output_dir                  = os.path.join(output_dir, "checkpoints"),
        eval_strategy               = "steps",
        eval_steps                  = 1000,
        logging_steps               = 100,
        save_steps                  = 5000,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        gradient_accumulation_steps = 5,
        num_train_epochs            = args.epochs,
        learning_rate               = 1e-5,      
        max_grad_norm               = 2,          
        weight_decay                = 0.01,      
        seed                        = SEED,
        bf16                        = True,
        report_to                   = "none",   
        save_total_limit            = 2,
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        dataloader_num_workers      = 0,
    )

    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = train_dataset,
        eval_dataset  = eval_dataset,
        tokenizer     = tokenizer,
        callbacks     = [LoggingCallback(logger)],
    )

    # ── Entraînement ───────────────────────────────────────────────────────────
    print("\n[5/5] Démarrage de l'entraînement ...\n")
    t_start = time.time()
    trainer.train(resume_from_checkpoint=False)
    elapsed = time.time() - t_start
    print(f"\n  Entraînement terminé en {elapsed/60:.1f} minutes")

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    final_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"  Modèle sauvegardé : {final_dir}")

    # ── Plots ──────────────────────────────────────────────────────────────────
    logger.save_plots(output_dir)
    print(f"\n  Logs CSV : {logger.log_file}")


# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NL2SH Fine-Tuning "
    )
    parser.add_argument("--model",      default="Qwen/Qwen2.5-Coder-3B-Instruct",
                        help="ID HuggingFace du modèle de base")
    parser.add_argument("--train",      default="train.csv")
    parser.add_argument("--test",       default="test.csv")
    parser.add_argument("--output",     default="results/finetune")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=6,
                        help="Réduire si OOM (défaut: 6 × 5 grad_acc = batch effectif 30)")
    args = parser.parse_args()
    finetune(args)
