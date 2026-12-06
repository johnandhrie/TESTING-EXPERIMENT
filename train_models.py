import os
import argparse
import ipaddress
import joblib
import numpy as np
import pandas as pd

from urllib.parse import urlparse
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


RANDOM_STATE = 42

FEATURES = [
    "url_length",
    "domain_length",
    "count_dots",
    "count_hyphens",
    "count_at",
    "count_question",
    "count_equal",
    "count_slash",
    "has_ip",
    "is_https",
    "digit_count",
    "has_CYRILLIC"
]


def normalize_url(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    return url


def extract_features(url):
    url = normalize_url(url)

    # Some threat feeds contain malformed IPv6 URLs (for example, unmatched
    # brackets). Keep extracting string-based features instead of aborting the
    # entire training run when urllib cannot parse one row.
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname or ""
        scheme = parsed.scheme.lower()
        try:
            ipaddress.ip_address(hostname)
            has_ip = 1
        except ValueError:
            has_ip = 0
    except ValueError:
        hostname = ""
        scheme = "https" if url.lower().startswith("https://") else "http"
        has_ip = 0

    return {
        "url_length": len(url),
        "domain_length": len(hostname),
        "count_dots": url.count("."),
        "count_hyphens": url.count("-"),
        "count_at": url.count("@"),
        "count_question": url.count("?"),
        "count_equal": url.count("="),
        "count_slash": url.count("/"),
        "has_ip": has_ip,
        "is_https": int(scheme == "https"),
        "digit_count": sum(char.isdigit() for char in url),
        "has_CYRILLIC": int(
            any("\u0400" <= char <= "\u04FF" for char in url)
        )
    }


def rule_based_prediction(features):
    score = 0

    if features["has_ip"]:
        score += 2

    if features["count_at"] > 0:
        score += 2

    if features["url_length"] > 75:
        score += 1

    if features["domain_length"] > 30:
        score += 1

    if features["count_dots"] >= 4:
        score += 1

    if features["count_hyphens"] >= 3:
        score += 1

    if features["digit_count"] >= 8:
        score += 1

    if features["has_CYRILLIC"]:
        score += 2

    if not features["is_https"]:
        score += 1

    return int(score >= 3)


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else 0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0
    }


def load_dataset(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read dataset CSV '{path}': {exc}") from exc

    # Accept the common url,type format as well as url,label.
    columns = {str(column).strip().lower(): column for column in df.columns}
    url_column = columns.get("url")
    label_column = columns.get("label") or columns.get("type")
    if url_column is None or label_column is None:
        raise ValueError(
            "Dataset CSV must have a URL column named 'url' and a label "
            "column named 'label' or 'type'. Rank-only domain lists such as "
            "Tranco/top-1m do not contain labels and cannot be used directly."
        )

    df = df[[url_column, label_column]].copy()
    df.columns = ["url", "label"]
    df = df.dropna(subset=["url", "label"])

    label_mapping = {
        "legitimate": 0, "benign": 0, "safe": 0, "good": 0,
        "0": 0, "0.0": 0,
        "phishing": 1, "malicious": 1, "malware": 1, "defacement": 1,
        "spam": 1, "bad": 1, "1": 1, "1.0": 1,
    }

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    unknown_labels = sorted(set(df["label"]) - set(label_mapping))
    if unknown_labels:
        preview = ", ".join(unknown_labels[:10])
        raise ValueError(
            "Unrecognized labels: " + preview + ". Use 0/1, benign/safe, "
            "or phishing/malicious labels."
        )
    df["label"] = df["label"].map(label_mapping)

    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""].copy()

    # Remove exact duplicate URLs within this source.
    df["normalized_url"] = df["url"].apply(normalize_url)
    df = df.drop_duplicates(subset=["normalized_url"])

    return df.reset_index(drop=True)


def run_training(dataset_paths, log=print):
    if not dataset_paths:
        raise ValueError("Enter at least one labeled dataset CSV path.")

    df = pd.concat(
        [load_dataset(path) for path in dataset_paths],
        ignore_index=True
    )

    # Conflicting labels for the same normalized URL cannot be used reliably.
    label_counts = df.groupby("normalized_url")["label"].nunique()
    conflicting_urls = set(label_counts[label_counts > 1].index)
    if conflicting_urls:
        df = df[~df["normalized_url"].isin(conflicting_urls)].copy()
    df = df.drop_duplicates(subset=["normalized_url"]).reset_index(drop=True)

    class_counts = df["label"].value_counts()
    if len(class_counts) != 2:
        raise ValueError(
            "The combined dataset must contain both label 0 and label 1. "
            f"Found: {class_counts.to_dict()}. Add a labeled dataset containing "
            "the missing class, such as malicious_phish_url_label.csv."
        )
    if class_counts.min() < 5:
        raise ValueError(
            "Five-fold evaluation requires at least five samples in each class. "
            f"Found: {class_counts.to_dict()}."
        )
    if conflicting_urls:
        log(
            f"Skipped {len(conflicting_urls):,} URLs that had conflicting labels "
            "across the input files."
        )
    log(f"Loaded {len(df):,} labeled URLs: {class_counts.to_dict()}")

    X = pd.DataFrame([
        extract_features(url)
        for url in df["url"]
    ])[FEATURES]

    y = df["label"].astype(int)

    models = {
        "LightGBM": LGBMClassifier(
            random_state=RANDOM_STATE,
            verbosity=-1
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss"
        )
    }

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    log("\nStarting five-fold evaluation...\n")

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(X, y), start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        predictions = {}

        # Rule-based approach: no model training.
        rule_predictions = [
            rule_based_prediction(features)
            for features in X_test.to_dict(orient="records")
        ]

        predictions["Rule-Based"] = rule_predictions

        # Train and test each machine learning model.
        for name, model in models.items():
            model.fit(X_train, y_train)
            predictions[name] = model.predict(X_test)

        for name, y_pred in predictions.items():
            metrics = calculate_metrics(y_test, y_pred)

            results.append({
                "fold": fold,
                "model": name,
                **metrics
            })

            log(
                f"Fold {fold} | {name} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"F1: {metrics['f1_score']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv("five_fold_results.csv", index=False)

    log("\nFive-fold evaluation completed.")
    log("Fold results saved to five_fold_results.csv.")

    # Refit the models on the complete dataset for GUI use.
    final_models = {}

    for name, model in models.items():
        model.fit(X, y)
        final_models[name] = model

    os.makedirs("artifacts", exist_ok=True)

    joblib.dump(
        {
            "models": final_models,
            "features": FEATURES
        },
        "artifacts/models.joblib"
    )

    log("\nModels saved to artifacts/models.joblib")
    return results_df


def launch_gui():
    import queue
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Digital Trap - Model Training")
    root.geometry("760x560")
    root.minsize(620, 420)

    selected_paths = []
    messages = queue.Queue()

    ttk.Label(
        root,
        text="Select one or more labeled CSV files",
        font=("Segoe UI", 14, "bold")
    ).pack(anchor="w", padx=16, pady=(16, 6))
    ttk.Label(
        root,
        text="Each file needs a url column and a label or type column. "
             "Combine files containing both label 0 and label 1."
    ).pack(anchor="w", padx=16, pady=(0, 8))

    list_frame = ttk.Frame(root)
    list_frame.pack(fill="x", padx=16)
    file_list = tk.Listbox(list_frame, height=5, selectmode=tk.EXTENDED)
    file_list.pack(side="left", fill="both", expand=True)
    list_scroll = ttk.Scrollbar(
        list_frame, orient="vertical", command=file_list.yview
    )
    list_scroll.pack(side="right", fill="y")
    file_list.configure(yscrollcommand=list_scroll.set)

    button_frame = ttk.Frame(root)
    button_frame.pack(fill="x", padx=16, pady=8)
    start_button = ttk.Button(button_frame, text="Start training")

    def add_files():
        paths = filedialog.askopenfilenames(
            title="Choose labeled CSV files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        for path in paths:
            if path not in selected_paths:
                selected_paths.append(path)
                file_list.insert(tk.END, path)

    def remove_files():
        for index in reversed(file_list.curselection()):
            file_list.delete(index)
            del selected_paths[index]

    ttk.Button(button_frame, text="Add CSV files…", command=add_files).pack(
        side="left"
    )
    ttk.Button(button_frame, text="Remove selected", command=remove_files).pack(
        side="left", padx=8
    )
    start_button.pack(side="right")

    ttk.Label(root, text="Training output").pack(
        anchor="w", padx=16, pady=(8, 4)
    )
    output_frame = ttk.Frame(root)
    output_frame.pack(fill="both", expand=True, padx=16, pady=(0, 8))
    output = tk.Text(output_frame, height=16, wrap="word", state="disabled")
    output.pack(side="left", fill="both", expand=True)
    output_scroll = ttk.Scrollbar(
        output_frame, orient="vertical", command=output.yview
    )
    output_scroll.pack(side="right", fill="y")
    output.configure(yscrollcommand=output_scroll.set)

    def append_output(message):
        output.configure(state="normal")
        output.insert(tk.END, str(message) + "\n")
        output.see(tk.END)
        output.configure(state="disabled")

    def start_training():
        if not selected_paths:
            messagebox.showwarning(
                "No dataset selected",
                "Add at least one labeled CSV file first.",
                parent=root
            )
            return
        start_button.configure(state="disabled")
        append_output("Starting training…")

        def worker():
            try:
                results_df = run_training(
                    selected_paths.copy(),
                    log=messages.put
                )
                messages.put(
                    ("results", results_df.to_dict(orient="records"))
                )
                messages.put(("done", None))
            except Exception as exc:
                messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    start_button.configure(command=start_training)

    def show_results(records):
        window = tk.Toplevel(root)
        window.title("Five-fold Training Results")
        window.geometry("900x420")
        ttk.Label(
            window,
            text="Per-fold metrics (mean and standard deviation omitted)",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=12, pady=10)

        columns = (
            "fold", "model", "accuracy", "precision",
            "recall", "f1_score", "fpr", "fnr"
        )
        table_frame = ttk.Frame(window)
        table_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        table = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings"
        )
        for column in columns:
            table.heading(column, text=column.replace("_", " ").title())
            table.column(column, width=100, anchor="center")
        table.column("model", width=140, anchor="w")
        table.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(
            table_frame, orient="vertical", command=table.yview
        )
        scrollbar.pack(side="right", fill="y")
        table.configure(yscrollcommand=scrollbar.set)

        for record in records:
            values = [
                record["fold"],
                record["model"],
                *(
                    f"{record[column]:.4f}"
                    for column in columns[2:]
                )
            ]
            table.insert("", tk.END, values=values)

    def process_messages():
        try:
            while True:
                item = messages.get_nowait()
                if isinstance(item, tuple) and item[0] == "results":
                    show_results(item[1])
                elif isinstance(item, tuple) and item[0] == "done":
                    append_output("Training finished.")
                    start_button.configure(state="normal")
                elif isinstance(item, tuple) and item[0] == "error":
                    append_output(f"Training failed: {item[1]}")
                    start_button.configure(state="normal")
                    messagebox.showerror(
                        "Training failed", item[1], parent=root
                    )
                else:
                    append_output(item)
        except queue.Empty:
            pass
        root.after(100, process_messages)

    process_messages()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(
        description="Train URL classifiers with a Tkinter GUI or CSV paths."
    )
    parser.add_argument(
        "dataset",
        nargs="*",
        help="One or more labeled CSV files with url,label or url,type columns.",
    )
    args = parser.parse_args()
    if args.dataset:
        run_training(args.dataset)
    else:
        launch_gui()


if __name__ == "__main__":
    main()
