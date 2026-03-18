"""
Network Anomaly Detection Demo
==============================
Trains a machine learning model on the NSL-KDD network intrusion
detection dataset and evaluates its ability to classify network
connections as normal or attack traffic.

Demonstrates two approaches:
  1. Rule-based detection (baseline — like Projects 3 and 5)
  2. ML-based detection (Random Forest classifier)

Compares their performance and visualises the results, showing why
ML outperforms fixed rules on network security data.

This is the core research concept behind AI-driven intrusion detection
for healthcare infrastructure in resource-constrained environments —
the focus of my PhD research.

Author: Rhema
Usage:  python detector.py                  (uses built-in sample data)
        python detector.py --download       (downloads real NSL-KDD dataset)
        python detector.py --data train.csv (use your own CSV)
"""

import argparse
import os
import sys
import warnings
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

warnings.filterwarnings("ignore")


# ── NSL-KDD column definitions ────────────────────────────────────────────────
# The NSL-KDD dataset has 41 features + 1 label (normal/attack type)

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

# Features to use for training (numeric + key categorical)
FEATURE_COLS = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "num_root", "num_file_creations", "count", "srv_count",
    "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_serror_rate", "dst_host_rerror_rate",
    "protocol_type", "service", "flag"
]

# NSL-KDD download URLs (20% subset — manageable size)
NSL_KDD_TRAIN_URL = (
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
    "KDDTrain+_20Percent.txt"
)
NSL_KDD_TEST_URL = (
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
    "KDDTest+.txt"
)


# ── Built-in synthetic sample data ───────────────────────────────────────────
# Mirrors NSL-KDD structure but generated for demonstration
# when the real dataset is not available.

def generate_sample_data(n_normal=300, n_attack=150, seed=42):
    """
    Generate synthetic network connection data for demonstration.
    Returns a DataFrame with NSL-KDD-like features and binary labels.
    """
    rng = np.random.default_rng(seed)

    def make_normal(n):
        return pd.DataFrame({
            "duration":             rng.integers(0, 10, n),
            "src_bytes":            rng.integers(100, 5000, n),
            "dst_bytes":            rng.integers(100, 8000, n),
            "land":                 np.zeros(n, dtype=int),
            "wrong_fragment":       np.zeros(n, dtype=int),
            "urgent":               np.zeros(n, dtype=int),
            "hot":                  rng.integers(0, 3, n),
            "num_failed_logins":    np.zeros(n, dtype=int),
            "logged_in":            rng.choice([0, 1], n, p=[0.2, 0.8]),
            "num_compromised":      np.zeros(n, dtype=int),
            "root_shell":           np.zeros(n, dtype=int),
            "num_root":             np.zeros(n, dtype=int),
            "num_file_creations":   np.zeros(n, dtype=int),
            "count":                rng.integers(1, 50, n),
            "srv_count":            rng.integers(1, 50, n),
            "serror_rate":          rng.uniform(0, 0.1, n),
            "rerror_rate":          rng.uniform(0, 0.1, n),
            "same_srv_rate":        rng.uniform(0.7, 1.0, n),
            "diff_srv_rate":        rng.uniform(0, 0.2, n),
            "dst_host_count":       rng.integers(100, 256, n),
            "dst_host_srv_count":   rng.integers(100, 256, n),
            "dst_host_same_srv_rate": rng.uniform(0.7, 1.0, n),
            "dst_host_serror_rate": rng.uniform(0, 0.1, n),
            "dst_host_rerror_rate": rng.uniform(0, 0.1, n),
            "protocol_type":        rng.choice(["tcp", "udp", "icmp"],
                                               n, p=[0.7, 0.25, 0.05]),
            "service":              rng.choice(["https", "http", "ftp",
                                                "ssh", "dns"], n),
            "flag":                 rng.choice(["SF", "S0", "REJ"],
                                               n, p=[0.9, 0.05, 0.05]),
            "label": ["normal"] * n
        })

    def make_attack(n):
        attack_types = rng.choice(
            ["DoS", "Probe", "R2L", "U2R"],
            n, p=[0.5, 0.3, 0.15, 0.05]
        )
        return pd.DataFrame({
            "duration":             rng.integers(0, 5, n),
            "src_bytes":            rng.integers(0, 500, n),
            "dst_bytes":            np.zeros(n, dtype=int),
            "land":                 rng.choice([0, 1], n, p=[0.8, 0.2]),
            "wrong_fragment":       rng.integers(0, 5, n),
            "urgent":               rng.integers(0, 3, n),
            "hot":                  rng.integers(0, 30, n),
            "num_failed_logins":    rng.integers(0, 5, n),
            "logged_in":            rng.choice([0, 1], n, p=[0.7, 0.3]),
            "num_compromised":      rng.integers(0, 10, n),
            "root_shell":           rng.choice([0, 1], n, p=[0.8, 0.2]),
            "num_root":             rng.integers(0, 5, n),
            "num_file_creations":   rng.integers(0, 5, n),
            "count":                rng.integers(1, 512, n),
            "srv_count":            rng.integers(1, 512, n),
            "serror_rate":          rng.uniform(0.5, 1.0, n),
            "rerror_rate":          rng.uniform(0.3, 1.0, n),
            "same_srv_rate":        rng.uniform(0, 0.3, n),
            "diff_srv_rate":        rng.uniform(0.5, 1.0, n),
            "dst_host_count":       rng.integers(1, 100, n),
            "dst_host_srv_count":   rng.integers(1, 100, n),
            "dst_host_same_srv_rate": rng.uniform(0, 0.3, n),
            "dst_host_serror_rate": rng.uniform(0.5, 1.0, n),
            "dst_host_rerror_rate": rng.uniform(0.3, 1.0, n),
            "protocol_type":        rng.choice(["tcp", "udp", "icmp"],
                                               n, p=[0.4, 0.2, 0.4]),
            "service":              rng.choice(["http", "ftp", "telnet",
                                                "smtp", "other"], n),
            "flag":                 rng.choice(["S0", "REJ", "RSTO",
                                                "SF"], n,
                                               p=[0.4, 0.3, 0.2, 0.1]),
            "label": list(attack_types)
        })

    df = pd.concat([make_normal(n_normal), make_attack(n_attack)],
                   ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ── Data loading ──────────────────────────────────────────────────────────────

def load_nsl_kdd(filepath):
    """Load NSL-KDD dataset from file."""
    df = pd.read_csv(filepath, header=None,
                     names=NSL_KDD_COLUMNS, low_memory=False)
    return df


def download_nsl_kdd(output_dir="data"):
    """Download NSL-KDD train and test sets."""
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "KDDTrain+_20Percent.txt")
    test_path  = os.path.join(output_dir, "KDDTest+.txt")

    for url, path, name in [
        (NSL_KDD_TRAIN_URL, train_path, "train"),
        (NSL_KDD_TEST_URL,  test_path,  "test"),
    ]:
        if os.path.exists(path):
            print(f"  {name} set already exists: {path}")
        else:
            print(f"  Downloading {name} set...")
            try:
                urllib.request.urlretrieve(url, path)
                print(f"  Saved to {path}")
            except Exception as e:
                print(f"  [ERROR] Download failed: {e}")
                print(f"  Download manually from:")
                print(f"  {url}")
                return None, None

    return train_path, test_path


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df, label_encoders=None, scaler=None, fit=True):
    """
    Encode categorical features and scale numeric ones.
    Returns (X, y, label_encoders, scaler).
    """
    df = df.copy()

    # Binary label: normal=0, attack=1
    df["binary_label"] = (df["label"] != "normal").astype(int)
    y = df["binary_label"].values

    # Keep only feature columns that exist in this dataframe
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()

    # Encode categorical columns
    cat_cols = ["protocol_type", "service", "flag"]
    if label_encoders is None:
        label_encoders = {}

    for col in cat_cols:
        if col not in X.columns:
            continue
        if fit:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        else:
            le = label_encoders.get(col)
            if le:
                known = set(le.classes_)
                X[col] = X[col].astype(str).apply(
                    lambda v: v if v in known else le.classes_[0]
                )
                X[col] = le.transform(X[col])

    # Fill any missing values
    X = X.fillna(0)

    # Scale
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, y, label_encoders, scaler


# ── Rule-based baseline ───────────────────────────────────────────────────────

def rule_based_predict(df):
    """
    Simple rule-based detector for comparison.
    Flags a connection as attack if ANY rule fires.
    These are the kind of fixed thresholds used in Projects 3 & 5.
    """
    df = df.copy()
    attack = (
        (df.get("num_failed_logins", 0) > 0)         |
        (df.get("root_shell",         0) == 1)        |
        (df.get("serror_rate",        0) > 0.5)       |
        (df.get("rerror_rate",        0) > 0.5)       |
        (df.get("wrong_fragment",     0) > 0)         |
        (df.get("land",               0) == 1)        |
        (df.get("num_compromised",    0) > 0)         |
        (df.get("src_bytes",          0) == 0)
    )
    return attack.astype(int).values


# ── Evaluation ────────────────────────────────────────────────────────────────

def print_comparison(y_true, y_rule, y_ml, model_name="Random Forest"):
    """Print a side-by-side comparison of rule-based vs ML detection."""
    acc_rule = accuracy_score(y_true, y_rule)
    acc_ml   = accuracy_score(y_true, y_ml)
    f1_rule  = f1_score(y_true, y_rule, zero_division=0)
    f1_ml    = f1_score(y_true, y_ml,   zero_division=0)

    print("\n" + "=" * 65)
    print("  Detection Performance Comparison")
    print("=" * 65)
    print(f"\n  {'Metric':<30} {'Rule-based':>12} {'ML (' + model_name + ')':>16}")
    print("  " + "-" * 60)
    print(f"  {'Accuracy':<30} {acc_rule:>11.1%} {acc_ml:>15.1%}")
    print(f"  {'F1 Score (attack detection)':<30} {f1_rule:>11.3f} {f1_ml:>15.3f}")

    cm_rule = confusion_matrix(y_true, y_rule)
    cm_ml   = confusion_matrix(y_true, y_ml)

    tn_r, fp_r, fn_r, tp_r = (cm_rule.ravel() if cm_rule.size == 4
                               else (0, 0, 0, 0))
    tn_m, fp_m, fn_m, tp_m = (cm_ml.ravel()   if cm_ml.size == 4
                               else (0, 0, 0, 0))

    print(f"\n  {'True positives (attacks caught)':<30} {tp_r:>12} {tp_m:>16}")
    print(f"  {'False positives (false alarms)':<30} {fp_r:>12} {fp_m:>16}")
    print(f"  {'False negatives (missed attacks)':<30} {fn_r:>12} {fn_m:>16}")
    print(f"  {'True negatives (normal, correct)':<30} {tn_r:>12} {tn_m:>16}")

    winner = model_name if f1_ml > f1_rule else "Rule-based"
    improvement = abs(f1_ml - f1_rule)
    print(f"\n  Winner: {winner}")
    if f1_ml > f1_rule:
        print(f"  ML improved F1 score by {improvement:.3f} over rule-based detection.")
    else:
        print(f"  Rule-based matched or exceeded ML on this dataset.")
    print("  (On real hospital traffic, ML advantage grows as patterns")
    print("   become more complex and varied.)")
    print("=" * 65)


def print_feature_importance(model, feature_names, top_n=10):
    """Print top features by importance."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    print(f"\n  Top {top_n} most important features for attack detection:")
    print("  " + "-" * 45)
    for rank, i in enumerate(indices, 1):
        name = feature_names[i] if i < len(feature_names) else f"feature_{i}"
        bar  = "#" * int(importances[i] * 200)
        print(f"  {rank:>2}. {name:<30} {importances[i]:.4f}  {bar}")


def print_attack_types(df_test, y_pred_ml):
    """Show breakdown of what attack types the model caught."""
    if "label" not in df_test.columns:
        return

    df_test = df_test.copy()
    df_test["predicted_attack"] = y_pred_ml
    df_test["true_attack"]      = (df_test["label"] != "normal").astype(int)

    attack_rows = df_test[df_test["true_attack"] == 1]
    if attack_rows.empty:
        return

    print("\n  Attack type breakdown:")
    print("  " + "-" * 45)
    print(f"  {'Attack type':<20} {'Total':>7} {'Caught':>8} {'Rate':>8}")
    print("  " + "-" * 45)

    for atype in sorted(attack_rows["label"].unique()):
        subset = attack_rows[attack_rows["label"] == atype]
        total  = len(subset)
        caught = subset["predicted_attack"].sum()
        rate   = caught / total if total > 0 else 0
        bar    = "#" * int(rate * 15)
        print(f"  {atype:<20} {total:>7} {caught:>8} {rate:>7.1%}  {bar}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ML-based network anomaly detection demo."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the real NSL-KDD dataset before running"
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Path to NSL-KDD formatted CSV file (optional)"
    )
    parser.add_argument(
        "--trees",
        type=int,
        default=100,
        help="Number of trees in Random Forest (default: 100)"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of data to use for testing (default: 0.25)"
    )
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  Network Anomaly Detection — ML vs Rule-Based Comparison")
    print("  Axim Hospital Network Security Research Demo")
    print("=" * 65)

    # ── Load data ─────────────────────────────────────────────────────────────
    if args.download:
        print("\n  Downloading NSL-KDD dataset...")
        train_path, _ = download_nsl_kdd()
        if train_path:
            args.data = train_path

    if args.data and os.path.exists(args.data):
        print(f"\n  Loading dataset: {args.data}")
        df = load_nsl_kdd(args.data)
        source = os.path.basename(args.data)
        print(f"  Loaded {len(df):,} records")
        # Limit to 10,000 for speed
        if len(df) > 10000:
            df = df.sample(10000, random_state=42).reset_index(drop=True)
            print(f"  Sampled to 10,000 records for demonstration speed")
    else:
        print("\n  Using built-in synthetic sample data.")
        print("  (Run with --download to use the real NSL-KDD dataset)")
        df = generate_sample_data(n_normal=300, n_attack=150)
        source = "synthetic_sample"
        print(f"  Generated {len(df)} records "
              f"({(df['label'] == 'normal').sum()} normal, "
              f"{(df['label'] != 'normal').sum()} attack)")

    # ── Split ─────────────────────────────────────────────────────────────────
    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=42,
        stratify=(df["label"] != "normal").astype(int)
    )

    print(f"\n  Train: {len(train_df):,} records | "
          f"Test: {len(test_df):,} records")

    # ── Preprocess ────────────────────────────────────────────────────────────
    print("\n  Preprocessing features...")
    X_train, y_train, encoders, scaler = preprocess(train_df, fit=True)
    X_test,  y_test,  _,        _      = preprocess(
        test_df, label_encoders=encoders, scaler=scaler, fit=False
    )

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    print(f"  Features used: {len(available_features)}")
    print(f"  Attack prevalence — train: "
          f"{y_train.mean():.1%} | test: {y_test.mean():.1%}")

    # ── Rule-based baseline ───────────────────────────────────────────────────
    print("\n  Running rule-based detector (baseline)...")
    y_rule = rule_based_predict(test_df)

    # ── Train ML model ────────────────────────────────────────────────────────
    print(f"  Training Random Forest ({args.trees} trees)...")
    t0  = datetime.now()
    clf = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )
    clf.fit(X_train, y_train)
    train_time = (datetime.now() - t0).total_seconds()
    print(f"  Training complete in {train_time:.1f}s")

    # ── Predict ───────────────────────────────────────────────────────────────
    y_pred_ml = clf.predict(X_test)

    # ── Results ───────────────────────────────────────────────────────────────
    print_comparison(y_test, y_rule, y_pred_ml)
    print_feature_importance(clf, available_features)
    print_attack_types(test_df, y_pred_ml)

    # ── Research implications ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Research implications for healthcare networks")
    print("=" * 65)
    print("""
  This demo illustrates the core problem motivating my PhD research:

  Rule-based IDS (Projects 3 & 5) require security engineers to
  manually define what "suspicious" looks like. In a hospital network
  in Ghana, attack patterns evolve faster than rules can be updated,
  and the staff time required to maintain rules is not available.

  ML-based detection learns what normal traffic looks like on THIS
  network and flags deviations — without requiring hand-crafted rules.

  The open research questions for resource-constrained healthcare:

  1. How do you train on scarce labelled attack data?
     (Most hospital networks have no historical attack logs)

  2. How do you deploy a model on low-power clinical hardware?
     (A Random Forest with 100 trees may be too large for edge devices)

  3. How do you handle concept drift?
     (Clinical workflows change; the model's "normal" becomes stale)

  4. How do you preserve patient data privacy during training?
     (Network logs may contain patient-identifiable information)

  These are the questions my PhD research will address.
    """)
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
