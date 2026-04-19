#!/usr/bin/env python3
"""Evaluate NCE v2 classifier — compare with Exp 4 (CE) and Exp 5 (NCE collapsed)."""

import json, sys, random
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from scipy.stats import pearsonr, spearmanr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-5b" / "checkpoints" / "best"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
RESULTS_DIR = Path.home() / "density-ratio-exp-5b" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 2048
BATCH_SIZE = 8
LABEL_MAP = {"qwen3": 1, "gemma4": 0}


class NCETraceDataset(Dataset):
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
            "true_ratio": torch.tensor(ex.get("true_log_density_ratio", 0.0), dtype=torch.float32),
        }


def evaluate_split(model, tokenizer, data, device, split_name):
    dataset = NCETraceDataset(data, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_labels, all_preds = [], []
    all_nce_logits, all_h_values, all_true_ratios, all_noise_lps = [], [], [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            noise_lp = batch["noise_logprob"]
            true_r = batch["true_ratio"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            h_x = outputs.logits.float().squeeze(-1).cpu()

            nce_logit = h_x - noise_lp
            preds = (nce_logit > 0).float()

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.numpy().tolist())
            all_nce_logits.extend(nce_logit.numpy().tolist())
            all_h_values.extend(h_x.numpy().tolist())
            all_true_ratios.extend(true_r.numpy().tolist())
            all_noise_lps.extend(noise_lp.numpy().tolist())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_nce_logits = np.array(all_nce_logits)
    all_h_values = np.array(all_h_values)
    all_true_ratios = np.array(all_true_ratios)
    all_noise_lps = np.array(all_noise_lps)

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels.astype(int), all_preds.astype(int), labels=[0, 1]).tolist()

    pr, pp = pearsonr(all_true_ratios, all_nce_logits)
    sr, sp = spearmanr(all_true_ratios, all_nce_logits)
    slope_res = linregress(all_true_ratios, all_nce_logits)

    agrees = np.mean(
        ((all_true_ratios > 0) & (all_nce_logits > 0)) |
        ((all_true_ratios < 0) & (all_nce_logits < 0))
    )

    true_qwen_lp = all_true_ratios + all_noise_lps
    h_vs_qwen_r, h_vs_qwen_p = pearsonr(true_qwen_lp, all_h_values)

    baseline_logit = -all_noise_lps
    baseline_r, _ = pearsonr(all_true_ratios, baseline_logit)
    baseline_slope = linregress(all_true_ratios, baseline_logit).slope

    metrics = {
        "split": split_name, "n_samples": len(all_labels),
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "f1": round(f1, 4),
        "confusion_matrix": cm,
        "density_ratio": {
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "spearman_r": round(float(sr), 4),
            "slope": round(float(slope_res.slope), 6),
            "intercept": round(float(slope_res.intercept), 2),
            "direction_agreement": round(float(agrees), 4),
        },
        "h_stats": {
            "mean": round(float(np.mean(all_h_values)), 2),
            "std": round(float(np.std(all_h_values)), 2),
            "min": round(float(np.min(all_h_values)), 2),
            "max": round(float(np.max(all_h_values)), 2),
        },
        "diagnostics": {
            "h_vs_true_qwen_logprob_r": round(float(h_vs_qwen_r), 4),
            "baseline_no_h_pearson_r": round(float(baseline_r), 4),
            "baseline_no_h_slope": round(float(baseline_slope), 6),
        },
    }
    print(f"  {split_name}: acc={acc:.4f} r={pr:.4f} slope={slope_res.slope:.4f} "
          f"dir={agrees:.1%} h_std={np.std(all_h_values):.1f} "
          f"h_vs_qwen_r={h_vs_qwen_r:.4f} baseline_r={baseline_r:.4f}")
    return metrics, all_labels, all_preds, all_nce_logits, all_true_ratios, all_h_values


def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n[1/5] Loading NCE v2 model (rank=64, num_labels=1)...")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, CHECKPOINT_DIR).to(device).eval()

    print("\n[2/5] Loading test data...")
    splits = {}

    with open(SRC_DATA_DIR / "test_math.jsonl") as f:
        splits["math"] = [json.loads(l) for l in f]

    with open(SRC_DATA_DIR / "test_coding.jsonl") as f:
        all_coding = [json.loads(l) for l in f]
    coding_problems = sorted(set(d["problem_id"] for d in all_coding))
    test_coding_probs = set(coding_problems[15:])
    splits["coding"] = [d for d in all_coding if d["problem_id"] in test_coding_probs]

    with open(SRC_DATA_DIR / "test_general.jsonl") as f:
        splits["general"] = [json.loads(l) for l in f]

    for sn, data in splits.items():
        data[:] = [d for d in data if not d["trace"].startswith("[ERROR") and d.get("cond_logprob_gemma4") is not None]
        print(f"  {sn}: {len(data)}")

    print(f"\n[3/5] Evaluating NCE v2 classifier...")
    all_metrics = {}
    all_logits_combined, all_ratios_combined, all_h_combined = [], [], []

    for sn, data in splits.items():
        m, labels, preds, logits, ratios, h_vals = evaluate_split(model, tokenizer, data, device, sn)
        all_metrics[sn] = m
        all_logits_combined.extend(logits.tolist())
        all_ratios_combined.extend(ratios.tolist())
        all_h_combined.extend(h_vals.tolist())

    all_logits_combined = np.array(all_logits_combined)
    all_ratios_combined = np.array(all_ratios_combined)
    all_h_combined = np.array(all_h_combined)

    pr, pp = pearsonr(all_ratios_combined, all_logits_combined)
    sr, sp = spearmanr(all_ratios_combined, all_logits_combined)
    slope_res = linregress(all_ratios_combined, all_logits_combined)
    agrees = np.mean(
        ((all_ratios_combined > 0) & (all_logits_combined > 0)) |
        ((all_ratios_combined < 0) & (all_logits_combined < 0))
    )

    combined = {
        "pearson_r": round(float(pr), 4),
        "spearman_r": round(float(sr), 4),
        "slope": round(float(slope_res.slope), 6),
        "intercept": round(float(slope_res.intercept), 2),
        "direction_agreement": round(float(agrees), 4),
        "n": len(all_ratios_combined),
        "h_std": round(float(np.std(all_h_combined)), 2),
    }

    print(f"\n  COMBINED: r={pr:.4f} slope={slope_res.slope:.4f} dir={agrees:.1%} "
          f"h_std={np.std(all_h_combined):.1f} n={len(all_ratios_combined)}")

    print("\n[4/5] Generating plots...")

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    ax = axes[0]
    qwen_mask = all_ratios_combined > 0
    ax.scatter(all_ratios_combined[qwen_mask], all_logits_combined[qwen_mask],
               alpha=0.5, s=20, c='tab:blue', label='Qwen3.5-4B traces')
    ax.scatter(all_ratios_combined[~qwen_mask], all_logits_combined[~qwen_mask],
               alpha=0.5, s=20, c='tab:orange', label='Gemma-4-E4B-it traces')
    xr = [all_ratios_combined.min(), all_ratios_combined.max()]
    ax.plot(xr, [slope_res.slope * x + slope_res.intercept for x in xr],
            'k--', lw=2, label=f'Linear fit (slope={slope_res.slope:.4f})')
    ax.plot(xr, xr, ':', color='green', alpha=0.5, lw=1.5, label='Perfect estimator (slope=1)')
    ax.axhline(y=0, color='gray', alpha=0.3, lw=0.5)
    ax.axvline(x=0, color='gray', alpha=0.3, lw=0.5)
    ax.set_xlabel("True log density ratio: log p_qwen3(x|y) - log p_gemma4(x|y)")
    ax.set_ylabel("NCE logit: h(x) - log p_gemma4(x|y)")
    ax.set_title(f"Exp 5b: NCE Logit vs True Density Ratio\n"
                 f"r={pr:.3f}, rho={sr:.3f}, direction={agrees:.0%}, slope={slope_res.slope:.4f}, n={len(all_ratios_combined)}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.scatter(all_ratios_combined, all_h_combined, alpha=0.5, s=20, c='tab:purple')
    h_slope = linregress(all_ratios_combined, all_h_combined)
    ax2.plot(xr, [h_slope.slope * x + h_slope.intercept for x in xr],
             'k--', lw=2, label=f'h(x) slope vs ratio: {h_slope.slope:.4f}')
    ax2.set_xlabel("True log density ratio")
    ax2.set_ylabel("h(x) — learned component")
    ax2.set_title(f"h(x) vs True Ratio (std={np.std(all_h_combined):.1f})\n"
                  f"If collapsed: flat cloud. If learning: positive slope.")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plot_ratio_validation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot to {RESULTS_DIR / 'plot_ratio_validation.png'}")

    print("\n[5/5] Saving results...")
    results = {
        "per_domain": all_metrics,
        "combined": combined,
        "loss_type": "NCE + variance regularization",
        "comparison": {
            "exp4_ce": {"pearson_r": 0.7799, "slope": 0.0136, "direction_agreement": 0.8225, "h_std": "N/A (CE)"},
            "exp5_nce_collapsed": {"pearson_r": 0.9166, "slope": 0.7569, "direction_agreement": 0.7882, "h_std": 0.0},
            "exp5b_nce_varreg": {
                "pearson_r": combined["pearson_r"],
                "slope": combined["slope"],
                "direction_agreement": combined["direction_agreement"],
                "h_std": combined["h_std"],
            },
        },
    }

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    scatter = {
        "nce_logits": all_logits_combined.tolist(),
        "true_ratios": all_ratios_combined.tolist(),
        "h_values": all_h_combined.tolist(),
    }
    with open(RESULTS_DIR / "scatter_data.json", "w") as f:
        json.dump(scatter, f, indent=2)

    lines = [
        "=" * 60,
        "DENSITY RATIO ESTIMATOR 5b — NCE + VARIANCE REGULARIZATION",
        "Qwen3.5-4B vs Gemma-4-E4B-it",
        "Fix: variance reg on h(x), LoRA rank 64, LR 5e-5",
        "=" * 60, "",
        f"Model: {MODEL_NAME} + LoRA (rank=64, num_labels=1)", "",
        "--- Per-Domain Results ---",
    ]
    for sn, m in all_metrics.items():
        dr = m["density_ratio"]
        hs = m["h_stats"]
        diag = m["diagnostics"]
        lines.append(f"  {sn}: acc={m['accuracy']:.4f} r={dr['pearson_r']:.4f} "
                     f"slope={dr['slope']:.4f} dir={dr['direction_agreement']:.1%} "
                     f"h_std={hs['std']:.1f} h_vs_qwen={diag['h_vs_true_qwen_logprob_r']:.4f} (n={m['n_samples']})")

    lines.append(f"\n--- COMBINED DENSITY RATIO ---")
    lines.append(f"  Pearson r  = {combined['pearson_r']:.4f}")
    lines.append(f"  Spearman r = {combined['spearman_r']:.4f}")
    lines.append(f"  Slope      = {combined['slope']:.4f}")
    lines.append(f"  Direction  = {combined['direction_agreement']:.1%}")
    lines.append(f"  h(x) std   = {combined['h_std']:.1f}")
    lines.append(f"  n          = {combined['n']}")

    lines.append(f"\n--- THREE-WAY COMPARISON ---")
    lines.append(f"  {'Metric':<25} {'Exp4 (CE)':>12} {'Exp5 (NCE)':>12} {'Exp5b (VarReg)':>14}")
    lines.append(f"  {'Pearson r':<25} {'0.7799':>12} {'0.9166':>12} {combined['pearson_r']:>14.4f}")
    lines.append(f"  {'Slope':<25} {'0.0136':>12} {'0.7569':>12} {combined['slope']:>14.4f}")
    lines.append(f"  {'Direction':<25} {'0.8225':>12} {'0.7882':>12} {combined['direction_agreement']:>14.4f}")
    lines.append(f"  {'h(x) std':<25} {'N/A':>12} {'0.0':>12} {combined['h_std']:>14.1f}")

    lines.append(f"\n--- KEY QUESTIONS ---")
    h_std = combined['h_std']
    if h_std > 10:
        lines.append(f"  h(x) collapse fixed? YES (std={h_std:.1f})")
    elif h_std > 1:
        lines.append(f"  h(x) collapse fixed? PARTIAL (std={h_std:.1f})")
    else:
        lines.append(f"  h(x) collapse fixed? NO (std={h_std:.1f}) — need stronger regularization")

    if combined['slope'] > 0.9:
        lines.append(f"  Slope near 1.0? YES ({combined['slope']:.4f})")
    elif combined['slope'] > 0.76:
        lines.append(f"  Slope improved over Exp5? YES ({combined['slope']:.4f} > 0.7569)")
    else:
        lines.append(f"  Slope improved over Exp5? NO ({combined['slope']:.4f})")

    for sn, m in all_metrics.items():
        diag = m["diagnostics"]
        lines.append(f"  {sn}: h adds value? baseline_r={diag['baseline_no_h_pearson_r']:.4f} "
                     f"vs with_h_r={m['density_ratio']['pearson_r']:.4f} "
                     f"(delta={m['density_ratio']['pearson_r'] - diag['baseline_no_h_pearson_r']:+.4f})")

    summary = "\n".join(lines)
    with open(RESULTS_DIR / "summary.txt", "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
