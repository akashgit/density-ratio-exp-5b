#!/usr/bin/env python3
"""Train NCE classifier with variance regularization to prevent h(x) collapse."""

import json, os, sys, random
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-5b" / "checkpoints" / "best"
RESULTS_DIR = Path.home() / "density-ratio-exp-5b" / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 2048
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 15
PATIENCE = 5
VAL_SPLIT = 0.2

LORA_RANK = 64
LORA_ALPHA = 128
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]

VAR_REG_LAMBDA = 0.01
VAR_REG_MIN = 100.0

LABEL_MAP = {"qwen3": 1, "gemma4": 0}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NCETraceDataset(Dataset):
    """Each sample: input_ids, attention_mask, label, noise_logprob."""
    def __init__(self, examples, tokenizer, max_length=MAX_LENGTH):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["trace"], truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(LABEL_MAP[ex["model"]], dtype=torch.float32),
            "noise_logprob": torch.tensor(ex["cond_logprob_gemma4"], dtype=torch.float32),
        }


def nce_loss_with_var_reg(h_x, noise_logprob, labels, var_lambda=VAR_REG_LAMBDA, var_min=VAR_REG_MIN):
    """
    NCE loss + variance regularization on h(x).

    h_x: model output, shape (batch,) — should learn log p_qwen(x|y)
    noise_logprob: log p_gemma(x|y), precomputed
    labels: 1 for data (qwen3), 0 for noise (gemma4)

    NCE logit = h(x) - log p_gemma(x|y)
    At optimum: h(x) = log p_qwen(x|y)

    Variance reg: penalize max(0, var_min - Var(h(x))) to prevent collapse to constant.
    """
    logit = h_x - noise_logprob
    nce_loss = nn.functional.binary_cross_entropy_with_logits(logit, labels)

    h_var = h_x.var()
    var_penalty = var_lambda * torch.clamp(var_min - h_var, min=0.0)

    total_loss = nce_loss + var_penalty
    return total_loss, nce_loss, var_penalty, logit, h_var


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    print(f"\n[1/6] Loading data from {SRC_DATA_DIR}...")

    with open(SRC_DATA_DIR / "train.jsonl") as f:
        train_data = [json.loads(l) for l in f]

    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        coding_data = [json.loads(l) for l in f]

    coding_problems = sorted(set(d["problem_id"] for d in coding_data))
    train_coding_probs = set(coding_problems[:15])
    coding_train = [d for d in coding_data if d["problem_id"] in train_coding_probs]
    print(f"  Adding {len(coding_train)} coding traces to training")
    train_data.extend(coding_train)

    train_data = [d for d in train_data if not d["trace"].startswith("[ERROR")
                  and d.get("cond_logprob_gemma4") is not None]
    print(f"  Total training traces: {len(train_data)}")

    random.shuffle(train_data)
    qwen_d = [d for d in train_data if d["model"] == "qwen3"]
    gemma_d = [d for d in train_data if d["model"] == "gemma4"]

    val_qwen = qwen_d[:int(len(qwen_d) * VAL_SPLIT)]
    train_qwen = qwen_d[int(len(qwen_d) * VAL_SPLIT):]
    val_gemma = gemma_d[:int(len(gemma_d) * VAL_SPLIT)]
    train_gemma = gemma_d[int(len(gemma_d) * VAL_SPLIT):]

    final_train = train_qwen + train_gemma
    final_val = val_qwen + val_gemma
    random.shuffle(final_train)
    random.shuffle(final_val)

    print(f"  Train: {len(final_train)} (qwen3={len(train_qwen)}, gemma4={len(train_gemma)})")
    print(f"  Val: {len(final_val)} (qwen3={len(val_qwen)}, gemma4={len(val_gemma)})")

    noise_lps = [d["cond_logprob_gemma4"] for d in final_train]
    print(f"  Noise logprob range: [{min(noise_lps):.0f}, {max(noise_lps):.0f}]")
    print(f"  Noise logprob mean: {sum(noise_lps)/len(noise_lps):.0f}")
    print(f"  Noise logprob std: {np.std(noise_lps):.0f}")

    qwen_lps = [d.get("cond_logprob_qwen3", 0) for d in final_train if d.get("cond_logprob_qwen3") is not None]
    if qwen_lps:
        print(f"  Qwen logprob range: [{min(qwen_lps):.0f}, {max(qwen_lps):.0f}]")
        print(f"  Qwen logprob std: {np.std(qwen_lps):.0f}")

    print("\n[2/6] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    print("\n[3/6] Applying LoRA (rank=64)...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES, lora_dropout=0.05, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)

    train_dataset = NCETraceDataset(final_train, tokenizer)
    val_dataset = NCETraceDataset(final_val, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    print(f"\n[4/6] Training NCE + variance reg (lambda={VAR_REG_LAMBDA}, min_var={VAR_REG_MIN})...")
    print(f"  LR={LEARNING_RATE}, LoRA rank={LORA_RANK}, epochs={NUM_EPOCHS}, patience={PATIENCE}")
    best_val_loss = float("inf")
    patience_counter = 0
    training_log = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss, total_nce, total_var_pen = 0, 0, 0
        all_preds, all_labels = [], []
        epoch_h_values = []

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            noise_lp = batch["noise_logprob"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            h_x = outputs.logits.float().squeeze(-1)

            loss, nce_l, var_p, logit, h_var = nce_loss_with_var_reg(h_x, noise_lp, labels)
            total_loss += loss.item()
            total_nce += nce_l.item()
            total_var_pen += var_p.item()

            epoch_h_values.extend(h_x.detach().cpu().tolist())

            preds = (logit > 0).float()
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (step + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{NUM_EPOCHS}, Step {step+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f} (NCE: {nce_l.item():.4f}, VarPen: {var_p.item():.4f}) "
                      f"h_var: {h_var.item():.2f}")

        train_loss = total_loss / len(train_loader)
        train_nce = total_nce / len(train_loader)
        train_var_pen = total_var_pen / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        train_h_mean = np.mean(epoch_h_values)
        train_h_std = np.std(epoch_h_values)
        train_h_min = np.min(epoch_h_values)
        train_h_max = np.max(epoch_h_values)

        model.eval()
        val_loss_total, val_nce_total = 0, 0
        val_preds, val_labels = [], []
        val_h_values = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_b = batch["labels"].to(device)
                noise_lp = batch["noise_logprob"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                h_x = outputs.logits.float().squeeze(-1)

                loss_b, nce_l_b, var_p_b, logit, h_var = nce_loss_with_var_reg(h_x, noise_lp, labels_b)
                val_loss_total += loss_b.item()
                val_nce_total += nce_l_b.item()

                preds = (logit > 0).float()
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels_b.cpu().tolist())
                val_h_values.extend(h_x.cpu().tolist())

        val_loss = val_loss_total / len(val_loader)
        val_nce = val_nce_total / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_h_mean = np.mean(val_h_values)
        val_h_std = np.std(val_h_values)

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_nce_loss": round(train_nce, 4),
            "train_var_penalty": round(train_var_pen, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_nce_loss": round(val_nce, 4),
            "val_acc": round(val_acc, 4),
            "train_h_stats": {
                "mean": round(float(train_h_mean), 2),
                "std": round(float(train_h_std), 2),
                "min": round(float(train_h_min), 2),
                "max": round(float(train_h_max), 2),
            },
            "val_h_stats": {
                "mean": round(float(val_h_mean), 2),
                "std": round(float(val_h_std), 2),
            },
        }
        training_log.append(epoch_log)

        h_collapsed = "YES (COLLAPSED)" if train_h_std < 1.0 else f"no (std={train_h_std:.1f})"

        print(f"\n  Epoch {epoch+1}: loss={train_loss:.4f} (nce={train_nce:.4f} var_pen={train_var_pen:.4f})"
              f" acc={train_acc:.4f}"
              f"\n    val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
              f"\n    h(x): mean={train_h_mean:.1f} std={train_h_std:.1f} "
              f"range=[{train_h_min:.1f}, {train_h_max:.1f}]"
              f"\n    h collapsed? {h_collapsed}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  >>> New best val_loss={val_loss:.4f}. Saving checkpoint...")
            model.save_pretrained(CHECKPOINT_DIR)
            tokenizer.save_pretrained(CHECKPOINT_DIR)
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}.")
                break

    final_h_std = training_log[-1]["train_h_stats"]["std"]
    if final_h_std < 1.0:
        print(f"\n  *** WARNING: h(x) STILL COLLAPSED (std={final_h_std:.2f}). "
              f"Variance reg may need higher lambda or min_var. ***")
    else:
        print(f"\n  h(x) is varying (std={final_h_std:.1f}). Collapse prevented.")

    print("\n[5/6] Saving training results...")
    results = {
        "hyperparameters": {
            "model": MODEL_NAME, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "epochs": NUM_EPOCHS, "patience": PATIENCE,
            "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
            "lora_targets": LORA_TARGET_MODULES, "seed": SEED,
            "train_size": len(final_train), "val_size": len(final_val),
            "task": "qwen3_vs_gemma4_nce_v2",
            "loss": "NCE + variance regularization",
            "var_reg_lambda": VAR_REG_LAMBDA,
            "var_reg_min": VAR_REG_MIN,
            "num_labels": 1,
            "coding_in_training": True,
        },
        "training_log": training_log,
        "best_val_loss": round(best_val_loss, 4),
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "training_curves.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[6/6] Done! Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
