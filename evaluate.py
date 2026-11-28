import os
import sys
import json
import argparse
import time
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from inference.model_utils import load_detector_model
from inference.reliability_utils import predict_reliable, STANDARD_PREPROCESS

def compute_metrics(y_true, y_probs, threshold=0.50):
    """
    Computes classification metrics at a given threshold.
    """
    y_pred = (np.array(y_probs) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    try:
        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_probs)
        else:
            auc = float('nan')
    except Exception:
        auc = float('nan')

    return {
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

def find_optimal_threshold(y_true, y_probs):
    """
    Sweeps thresholds from 0.05 to 0.95 to find:
    - Best F1 threshold
    - Best Youden's J threshold (Sensitivity + Specificity - 1)
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    best_f1_th = 0.50
    best_f1_score = -1.0

    best_youden_th = 0.50
    best_youden_val = -2.0

    for th in thresholds:
        m = compute_metrics(y_true, y_probs, threshold=th)
        if m["f1"] > best_f1_score:
            best_f1_score = m["f1"]
            best_f1_th = th
        sensitivity = m["recall"]
        specificity = 1.0 - m["fpr"]
        youden = sensitivity + specificity - 1.0
        if youden > best_youden_val:
            best_youden_val = youden
            best_youden_th = th

    return best_f1_th, best_youden_th

def compute_ece(y_true, y_probs, n_bins=10):
    """
    Computes Expected Calibration Error (ECE).
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        mask = (y_probs >= bin_lower) & (y_probs < bin_upper)
        if i == n_bins - 1:
            mask = mask | (y_probs == 1.0)
        bin_size = np.sum(mask)
        if bin_size > 0:
            bin_acc = np.mean(np.array(y_true)[mask] == (np.array(y_probs)[mask] >= 0.5).astype(int))
            bin_conf = np.mean(np.array(y_probs)[mask])
            ece += (bin_size / total) * abs(bin_acc - bin_conf)
    return ece

def evaluate_dataset(model, dataset_dir: str, mode: str = "combined"):
    """
    Evaluates dataset directory structured as:
        dataset_dir/real/*.jpg
        dataset_dir/fake/*.jpg
    """
    real_dir = os.path.join(dataset_dir, "real")
    fake_dir = os.path.join(dataset_dir, "fake")

    if not (os.path.isdir(real_dir) and os.path.isdir(fake_dir)):
        # Check if subdirectories are train/val
        val_real = os.path.join(dataset_dir, "validation", "real")
        val_fake = os.path.join(dataset_dir, "validation", "fake")
        if os.path.isdir(val_real) and os.path.isdir(val_fake):
            real_dir, fake_dir = val_real, val_fake
        else:
            return None, "Directory must contain 'real/' and 'fake/' subdirectories."

    real_files = [os.path.join(real_dir, f) for f in os.listdir(real_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    fake_files = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if len(real_files) == 0 and len(fake_files) == 0:
        return None, "No image files (.jpg, .jpeg, .png) found in real/ or fake/ subdirectories."

    all_samples = [(f, 0) for f in real_files] + [(f, 1) for f in fake_files]

    y_true = []
    y_probs = []
    faces_detected_list = []
    durations = []

    print(f"\n[Evaluating {len(all_samples)} samples in mode='{mode}'] Real: {len(real_files)}, Fake: {len(fake_files)}")

    for idx, (img_path, label) in enumerate(all_samples):
        try:
            image = Image.open(img_path).convert("RGB")
            t0 = time.time()
            probs, meta = predict_reliable(model, STANDARD_PREPROCESS, image, device="cpu", mode=mode)
            durations.append(time.time() - t0)
            fake_p = probs[1].item()

            y_true.append(label)
            y_probs.append(fake_p)
            faces_detected_list.append(meta["faces_detected"])
        except Exception as e:
            print(f"Warning: Failed to process {img_path}: {e}")

    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return None, f"Insufficient class diversity: need at least 1 real and 1 fake sample. (Found {len(real_files)} real, {len(fake_files)} fake)"

    y_true = np.array(y_true)
    y_probs = np.array(y_probs)

    # 1. Base metrics at threshold 0.50
    m_base = compute_metrics(y_true, y_probs, threshold=0.50)

    # 2. Optimal threshold search
    best_f1_th, best_youden_th = find_optimal_threshold(y_true, y_probs)
    m_opt = compute_metrics(y_true, y_probs, threshold=best_youden_th)

    # 3. Calibration ECE
    ece = compute_ece(y_true, y_probs)

    return {
        "mode": mode,
        "sample_count": len(y_true),
        "real_count": int(np.sum(y_true == 0)),
        "fake_count": int(np.sum(y_true == 1)),
        "base_metrics_0_50": m_base,
        "optimal_youden_threshold": best_youden_th,
        "optimal_f1_threshold": best_f1_th,
        "metrics_at_optimal": m_opt,
        "ece": ece,
        "avg_latency_ms": float(np.mean(durations) * 1000) if durations else 0.0,
        "face_detection_rate": float(np.mean(np.array(faces_detected_list) > 0)) if faces_detected_list else 0.0,
        "y_true": y_true.tolist(),
        "y_probs": y_probs.tolist()
    }, None

def print_report(res):
    print("\n" + "="*65)
    print(f"EVALUATION REPORT: mode='{res['mode']}' (N={res['sample_count']})")
    print(f"Real Samples: {res['real_count']} | Fake Samples: {res['fake_count']}")
    print(f"Average Latency: {res['avg_latency_ms']:.1f} ms | Face Detection Rate: {res['face_detection_rate']*100:.1f}%")
    print("="*65)

    b = res["base_metrics_0_50"]
    print("\n[Metrics at Default Threshold = 0.50]")
    print(f"  Accuracy:               {b['accuracy']*100:.2f}%")
    print(f"  Precision:              {b['precision']*100:.2f}%")
    print(f"  Recall (Sensitivity):   {b['recall']*100:.2f}%")
    print(f"  F1-Score:               {b['f1']*100:.2f}%")
    print(f"  ROC-AUC:                {b['roc_auc']:.4f}")
    print(f"  False Positive Rate:    {b['fpr']*100:.2f}% (genuine misclassified as fake)")
    print(f"  False Negative Rate:    {b['fnr']*100:.2f}% (fakes misclassified as real)")
    print(f"  Confusion Matrix:       TN={b['tn']}, FP={b['fp']} | FN={b['fn']}, TP={b['tp']}")
    print(f"  Expected Calib. Error:  {res['ece']:.4f}")

    opt = res["metrics_at_optimal"]
    print(f"\n[Metrics at Calibrated / Optimal Threshold = {res['optimal_youden_threshold']:.2f}]")
    print(f"  Accuracy:               {opt['accuracy']*100:.2f}%")
    print(f"  Precision:              {opt['precision']*100:.2f}%")
    print(f"  Recall (Sensitivity):   {opt['recall']*100:.2f}%")
    print(f"  F1-Score:               {opt['f1']*100:.2f}%")
    print(f"  False Positive Rate:    {opt['fpr']*100:.2f}%")
    print(f"  False Negative Rate:    {opt['fnr']*100:.2f}%")
    print(f"  Confusion Matrix:       TN={opt['tn']}, FP={opt['fp']} | FN={opt['fn']}, TP={opt['tp']}")
    print("="*65 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate deepfake detector on labeled validation dataset")
    parser.add_argument("--dataset_dir", default="data/validation",
                        help="Path to validation directory with 'real' and 'fake' subfolders (default: data/validation)")
    parser.add_argument("--mode", choices=["combined", "full_image", "face_only"], default="combined",
                        help="Inference mode to evaluate")
    parser.add_argument("--compare_modes", action="store_true",
                        help="Evaluate and compare full_image, face_only, and combined modes")
    parser.add_argument("--save_calibration", action="store_true",
                        help="Save optimal threshold to models/calibration.json")
    args = parser.parse_args()

    if not os.path.exists(args.dataset_dir):
        print("\n" + "="*65)
        print("⚠️  [INSUFFICIENT VALIDATION EVIDENCE]")
        print(f"Validation dataset path does not exist: '{args.dataset_dir}'")
        print("\nTo evaluate the detector scientifically:")
        print(f"  1. Create '{args.dataset_dir}/real/' and place genuine sample images there.")
        print(f"  2. Create '{args.dataset_dir}/fake/' and place manipulated sample images there.")
        print(f"  3. Run: python evaluate.py --dataset_dir {args.dataset_dir}")
        print("="*65 + "\n")
        sys.exit(0)

    model = load_detector_model()

    if args.compare_modes:
        print("\n" + "="*65)
        print("RUNNING MULTI-MODE SCIENTIFIC COMPARISON")
        print("Comparing: full_image vs face_only vs combined")
        print("="*65)
        modes = ["full_image", "face_only", "combined"]
        results = {}
        for m in modes:
            res, err = evaluate_dataset(model, args.dataset_dir, mode=m)
            if err:
                print(f"Error evaluating mode {m}: {err}")
                sys.exit(1)
            results[m] = res
            print_report(res)

        print("\n" + "="*70)
        print(f"{'Mode':<15} | {'Accuracy':<10} | {'F1-Score':<10} | {'FPR':<10} | {'ROC-AUC':<10}")
        print("-"*70)
        for m in modes:
            b = results[m]["base_metrics_0_50"]
            auc_str = f"{b['roc_auc']:.3f}" if not np.isnan(b['roc_auc']) else "N/A"
            print(f"{m:<15} | {b['accuracy']*100:>8.1f}% | {b['f1']*100:>8.1f}% | {b['fpr']*100:>8.1f}% | {auc_str:>10}")
        print("="*70 + "\n")
    else:
        res, err = evaluate_dataset(model, args.dataset_dir, mode=args.mode)
        if err:
            print("\n" + "="*65)
            print("⚠️  [INSUFFICIENT VALIDATION EVIDENCE]")
            print(f"Error: {err}")
            print("="*65 + "\n")
            sys.exit(0)
        print_report(res)

        if args.save_calibration:
            calib_data = {
                "dataset": args.dataset_dir,
                "sample_count": res["sample_count"],
                "optimal_threshold": float(res["optimal_youden_threshold"]),
                "optimal_f1_threshold": float(res["optimal_f1_threshold"]),
                "ece": float(res["ece"])
            }
            with open("models/calibration.json", "w") as f:
                json.dump(calib_data, f, indent=2)
            print(f"✅ Saved calibration parameters to models/calibration.json")
