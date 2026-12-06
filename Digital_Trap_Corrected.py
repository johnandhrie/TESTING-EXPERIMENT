"""Digital Trap: reproducible URL phishing detection comparison.

Three methods: static rule-based engine, XGBoost, and LightGBM.

IMPORTANT RESEARCH RULES
------------------------
* Train from a CSV that contains explicitly labeled PHISHING and BENIGN URLs.
  Other threat categories are not silently relabeled as phishing.
* A hostname-grouped, held-out partition is never used to fit the models.
* Five-fold validation runs ONLY within the training partition.
* The scanning interface uses the SAME fitted models evaluated on holdout.
* Unlabeled scans show predictions, agreement and latency, NEVER "accuracy".
* A labeled CSV scan reports classification metrics on recognized labeled rows
  when both classes are present; partial labels and host overlap are disclosed.
* An external dataset's supplied label is NOT automatically independently verified.
* Timing distinguishes model-only prediction from the shared end-to-end scan.

Install: pip install pandas numpy scikit-learn xgboost lightgbm
Launch:  python Digital_Trap_Corrected.py

Set a labeled training CSV with the "Train and evaluate" button. For the
original project, malicious_phish.csv contains a 'url' column and a 'type'
column; only its 'phishing' and 'benign' rows are eligible for this task.
"""

from __future__ import annotations

import csv
import ipaddress
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

RANDOM_STATE = 42
TRAINING_ROWS_PER_CLASS = 25_000  
HOLDOUT_FRACTION = 0.20
FOLDS = 5
BATCH_SIZE = 2_000
PREVIEW_ROWS = 250
RESULTS_FOLDER = "digital_trap_results"
FEATURE_NAMES = (
    "url_length", "domain_length", "count_dots", "count_hyphens", "count_at",
    "count_question", "count_equal", "count_slash", "has_ip", "is_https",
    "digit_count", "has_CYRILLIC",
)
URL_COLUMNS = {"url", "urls", "domain", "website", "link", "host"}
LABEL_COLUMNS = {"type", "label", "class", "category", "target", "is_phishing"}
PHISHING_LABELS = {"1", "true", "phish", "phishing"}
BENIGN_LABELS = {"0", "false", "benign", "legitimate", "legit", "safe", "clean", "non-phishing", "nonphishing"}


def parse_url(raw: str):
    """Parse explicit URLs and bare domains WITHOUT fabricating an HTTPS scheme.

    Returns original text, urlsplit object, lowercase hostname. A missing
    scheme is represented as absent: is_https = 0 (NOT a verified HTTP claim).
    """
    value = str(raw).strip()
    if not value or any(c.isspace() for c in value):
        raise ValueError("Empty URL or whitespace inside URL")
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value):
        parsed = urlsplit(value)
    else:
        parsed = urlsplit("//" + value)
    try:
        host = parsed.hostname
        _ = parsed.port  # fail early for invalid port
    except ValueError as exc:
        raise ValueError(f"Invalid host or port: {exc}") from exc
    if not host or ("." not in host and host.lower() != "localhost" and not _is_ip(host)):
        raise ValueError("Expected a domain name or IP host")
    if "@" in parsed.netloc:
        # user:password@host is a valid URL. Detection uses the original text.
        pass
    try:
        host.encode("idna")
    except UnicodeError as exc:
        raise ValueError("Invalid internationalized hostname") from exc
    return value, parsed, host.lower()


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def normalized_url(raw: str) -> str:
    """Comparison-only key: ignore scheme and fragment, preserve path/query."""
    value, parts, host = parse_url(raw)
    port = f":{parts.port}" if parts.port is not None else ""
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{host}{port}{path}{query}"


def extract_12_features(raw: str) -> dict[str, int]:
    value, parts, host = parse_url(raw)
    # The lexical features are calculated from exactly what the user supplied;
    # an omitted URL scheme stays omitted. Protocol status is not verified.
    return {
        "url_length": len(value),
        "domain_length": len(host),
        "count_dots": value.count("."),
        "count_hyphens": value.count("-"),
        "count_at": value.count("@"),
        "count_question": value.count("?"),
        "count_equal": value.count("="),
        "count_slash": value.count("/"),
        "has_ip": int(_is_ip(host)),
        "is_https": int(parts.scheme.lower() == "https"),
        "digit_count": sum(char.isdigit() for char in value),
        "has_CYRILLIC": int(any(
            "CYRILLIC" in unicodedata.name(char, "") for char in value
        )),
    }


class StaticRuleEngine:
    """Fixed rules: two or more triggers means phishing; no fitting."""

    def explain_single(self, features):
        reasons = []
        if features["url_length"] > 75:
            reasons.append("URL longer than 75 characters")
        if features["count_at"] > 0:
            reasons.append("Contains '@'")
        if features["has_ip"] == 1:
            reasons.append("IP address used as host")
        if features["is_https"] == 0:
            reasons.append("No explicit HTTPS scheme (may be absent)")
        if features["count_hyphens"] > 2:
            reasons.append("More than 2 hyphens")
        return len(reasons), reasons

    def predict_single(self, features):
        score, _ = self.explain_single(features)
        return int(score >= 2)

    def predict(self, data):
        # Vectorized equivalent of predict_single, unlike the original iterrows.
        import numpy as np
        scores = (
            (data["url_length"].to_numpy() > 75).astype("int8")
            + (data["count_at"].to_numpy() > 0).astype("int8")
            + (data["has_ip"].to_numpy() == 1).astype("int8")
            + (data["is_https"].to_numpy() == 0).astype("int8")
            + (data["count_hyphens"].to_numpy() > 2).astype("int8")
        )
        return (scores >= 2).astype("int8")


def read_csv_entries(file_path, include_labels=True):
    """Yield (url, label_or_None) from headered or rank,domain CSV files.

    Categories outside phishing/benign become None, never fabricated labels.
    The caller decides whether label completeness permits evaluation.
    """
    with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        def data_lines():
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    # URLhaus publishes its CSV column header as a comment.
                    # Keep commented lines that actually declare a URL column;
                    # ignore other metadata comments.
                    candidate = stripped.lstrip("# ").strip()
                    cells = next(csv.reader([candidate]), [])
                    if not any(cell.strip().lower() in URL_COLUMNS for cell in cells):
                        continue
                    yield candidate
                else:
                    yield line

        reader = csv.reader(data_lines())
        first = next(reader, None)
        if first is None:
            raise ValueError("CSV is empty")
        headers = [cell.strip().lower() for cell in first]
        url_col = next((i for i, h in enumerate(headers) if h in URL_COLUMNS), None)
        if url_col is not None:
            label_col = next((i for i, h in enumerate(headers) if h in LABEL_COLUMNS), None)
            rows = reader
        else:
            label_col = None
            # In Cisco/Tranco rank,domain format choose column 2.
            if len(first) >= 2 and first[0].strip().isdigit():
                url_col = 1
            else:
                candidates = []
                for i, item in enumerate(first):
                    try:
                        parse_url(item)
                        candidates.append(i)
                    except ValueError:
                        continue
                url_col = candidates[0] if candidates else 0
            rows = _with_first(first, reader)
        for row in rows:
            if len(row) <= url_col:
                continue
            url = row[url_col].strip()
            if not url:
                continue
            label = None
            if include_labels and label_col is not None and label_col < len(row):
                label = strict_label(row[label_col])
            yield url, label


def _with_first(first, rows):
    yield first
    yield from rows


def strict_label(value):
    value = str(value).strip().lower().replace(" ", "_")
    if value in PHISHING_LABELS:
        return 1
    if value in BENIGN_LABELS:
        return 0
    return None


def features_frame(urls):
    import pandas as pd
    return pd.DataFrame([extract_12_features(url) for url in urls], columns=FEATURE_NAMES)


def load_labeled_training(file_path, per_class=TRAINING_ROWS_PER_CLASS):
    """Reproducible per-class reservoir sample of uniquely keyed labeled URLs.

    Preserve the original source distribution counts and disclose the sampling
    cap. A balanced training sample is a DESIGN CHOICE, not a prevalence claim.
    """
    if per_class < 20:
        raise ValueError("Training sample cap must be at least 20 per class")
    rng = random.Random(RANDOM_STATE)
    reservoirs = {0: [], 1: []}
    counts = Counter()
    seen = {}
    conflicts = set()
    malformed = 0
    unrecognized = 0
    for url, label in read_csv_entries(file_path):
        try:
            key = normalized_url(url)
        except ValueError:
            malformed += 1
            continue
        if label is None:
            unrecognized += 1
            continue
        if key in seen:
            if seen[key] != label:
                conflicts.add(key)
            continue
        seen[key] = label
        counts[label] += 1
        n = counts[label]
        if n <= per_class:
            reservoirs[label].append((url, label, key))
        else:
            pick = rng.randrange(n)
            if pick < per_class:
                reservoirs[label][pick] = (url, label, key)
    rows = [item for items in reservoirs.values() for item in items if item[2] not in conflicts]
    if not rows or len({label for _, label, _ in rows}) != 2:
        raise ValueError("The training CSV must contain both phishing AND benign labels")
    if len(rows) < 100:
        raise ValueError("At least 100 usable labeled records are recommended")
    rng.shuffle(rows)
    urls = [url for url, _, _ in rows]
    labels = [label for _, label, _ in rows]
    hosts = [parse_url(url)[2] for url in urls]
    metadata = {
        "source": str(Path(file_path).resolve()),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "available_phishing": counts[1], "available_benign": counts[0],
        "sampled_phishing": sum(label == 1 for label in labels),
        "sampled_benign": sum(label == 0 for label in labels),
        "malformed": malformed, "ignored_categories": unrecognized,
        "conflicting_labels": len(conflicts),
        "per_class_cap": per_class,
        "grouping": "exact hostname",
    }
    return urls, labels, hosts, metadata


def _ratio(numer, denom):
    return numer / denom if denom else None


def metrics_from_confusion(tn, fp, fn, tp):
    """Return undefined rates as None; do not invent zero where denominator=0."""
    total = tn + fp + fn + tp
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision == 0 and recall == 0:
        f1 = 0.0  # conventional F1 for a detector with no positive hits
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "accuracy": _ratio(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
    }


def calculate_metrics(y_true, y_pred):
    import numpy as np
    truth, pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if len(truth) != len(pred) or not len(truth):
        raise ValueError("Matching nonempty truth and prediction arrays are required")
    tn = int(((truth == 0) & (pred == 0)).sum())
    fp = int(((truth == 0) & (pred == 1)).sum())
    fn = int(((truth == 1) & (pred == 0)).sum())
    tp = int(((truth == 1) & (pred == 1)).sum())
    return metrics_from_confusion(tn, fp, fn, tp)


def new_models():
    import lightgbm as lgb
    import xgboost as xgb
    # Match the original model defaults wherever possible, while explicitly
    # fixing seed / thread use. Record installed package versions in outputs.
    return {
        "Rule-based": StaticRuleEngine(),
        "XGBoost": xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=4),
        "LightGBM": lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=4),
    }


@dataclass
class TrainedSystem:
    models: dict
    train_source: str
    source_hostnames: set
    train_hostnames: set
    metadata: dict
    cv_folds: list
    cv_summary: list
    holdout_results: list
    holdout_predictions: list


def _time_prediction(model, data):
    import numpy as np
    start = time.perf_counter()
    predictions = np.asarray(model.predict(data), dtype=int)
    elapsed = (time.perf_counter() - start) * 1_000
    return predictions, elapsed / max(len(data), 1)


def _mean_std(values):
    import numpy as np
    usable = [v for v in values if v is not None]
    if not usable:
        return None, None
    return float(np.mean(usable)), float(np.std(usable, ddof=1)) if len(usable) > 1 else 0.0


def train_and_evaluate(file_path, per_class=TRAINING_ROWS_PER_CLASS, folds=FOLDS):
    import numpy as np
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    urls, labels, hosts, meta = load_labeled_training(file_path, per_class)
    X = features_frame(urls)
    y = np.asarray(labels, dtype=int)
    group = np.asarray(hosts, dtype=object)
    # An entire hostname stays within one partition. Use fixed seed for replay.
    for seed in range(RANDOM_STATE, RANDOM_STATE + 20):
        splitter = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_FRACTION, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, group))
        if set(np.unique(y[train_idx])) == {0, 1} and set(np.unique(y[test_idx])) == {0, 1}:
            break
    else:
        raise ValueError("Could not form training and holdout groups containing both labels")
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_hosts = group[train_idx]
    if len(set(train_hosts)) < folds:
        raise ValueError("Not enough distinct training hostnames for five folds")

    fold_rows = []
    for fold_num, (fi, vi) in enumerate(GroupKFold(n_splits=folds).split(X_train, y_train, train_hosts), 1):
        x_fit, x_val = X_train.iloc[fi], X_train.iloc[vi]
        y_fit, y_val = y_train[fi], y_train[vi]
        if len(set(y_fit)) < 2:
            raise ValueError(f"Fold {fold_num} training partition has only one class")
        models = new_models()
        for name, model in models.items():
            if name != "Rule-based":
                model.fit(x_fit, y_fit)
            pred, latency = _time_prediction(model, x_val)
            fold_rows.append({"fold": fold_num, "model": name, "samples": len(y_val),
                              **calculate_metrics(y_val, pred), "model_ms_per_url": latency})

    final_models = new_models()
    for name, model in final_models.items():
        if name != "Rule-based":
            model.fit(X_train, y_train)  # never use held-out rows for fitting

    holdout = []
    holdout_preds = []
    for name, model in final_models.items():
        pred, latency = _time_prediction(model, X_test)
        holdout.append({"model": name, "samples": len(y_test),
                        **calculate_metrics(y_test, pred), "model_ms_per_url": latency})
        for index, result in zip(test_idx, pred):
            holdout_preds.append({"url": urls[index], "hostname": hosts[index],
                                  "true_label": int(y[index]), "model": name,
                                  "predicted_label": int(result)})

    cv_summary = []
    for name in ("Rule-based", "XGBoost", "LightGBM"):
        subset = [r for r in fold_rows if r["model"] == name]
        summary = {"model": name}
        for metric in ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "model_ms_per_url"):
            summary[f"{metric}_mean"], summary[f"{metric}_sd"] = _mean_std([r[metric] for r in subset])
        cv_summary.append(summary)

    meta.update({
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "supervised_model_input": "12 extracted URL features only",
        "train_rows": len(train_idx), "holdout_rows": len(test_idx),
        "holdout_phishing": int(sum(y_test == 1)), "holdout_benign": int(sum(y_test == 0)),
        "train_phishing": int(sum(y_train == 1)), "train_benign": int(sum(y_train == 0)),
        "holdout_fraction": HOLDOUT_FRACTION, "cv_folds": folds,
        "random_state": RANDOM_STATE,
        "split_seed_used": seed,
        "label_provenance": "source-supplied categories (not independently verified)",
    })
    return TrainedSystem(final_models, str(Path(file_path).resolve()),
                         set(hosts), set(train_hosts), meta,
                         fold_rows, cv_summary, holdout, holdout_preds)


def _count_confusion(bucket, actual, prediction):
    if actual == 0 and prediction == 0:
        bucket["TN"] += 1
    elif actual == 0 and prediction == 1:
        bucket["FP"] += 1
    elif actual == 1 and prediction == 0:
        bucket["FN"] += 1
    else:
        bucket["TP"] += 1


def scan_csv_once(file_path, trained, run_number, prediction_output=None,
                  entries_override=None, evaluation_note=None):
    """Stream a CSV in bounded batches; log all URL predictions on run A.

    Report metrics on all recognized labeled rows when both classes are present.
    Status explicitly identifies partial labels or hostname overlap so scores
    are not mistaken for an independent, complete evaluation.
    """
    import numpy as np
    import pandas as pd
    started = time.perf_counter()
    scanned = rejected = unlabeled = 0
    class_counts = Counter()
    overlapping_hosts = 0
    positive = Counter()
    confusion = {name: Counter() for name in trained.models}
    latency_ms = Counter()
    pairs = Counter()
    preview = []
    output_handle = None
    writer = None
    if prediction_output:
        output_handle = open(prediction_output, "w", encoding="utf-8", newline="")
        writer = csv.writer(output_handle)
        writer.writerow(["url", "reference_label", *FEATURE_NAMES, *trained.models.keys()])

    def process(batch):
        nonlocal scanned, unlabeled, overlapping_hosts
        if not batch:
            return
        urls = [row[0] for row in batch]
        ground = [row[1] for row in batch]
        start = time.perf_counter()
        frame = pd.DataFrame([extract_12_features(url) for url in urls], columns=FEATURE_NAMES)
        feature_ms = (time.perf_counter() - start) * 1000
        latency_ms["feature_total"] += feature_ms
        predictions = {}
        for name, model in trained.models.items():
            t = time.perf_counter()
            predictions[name] = np.asarray(model.predict(frame), dtype=int)
            latency_ms[name] += (time.perf_counter() - t) * 1000
            positive[name] += int(np.sum(predictions[name] == 1))
        scanned += len(batch)
        for j, (url, label) in enumerate(batch):
            if label is None:
                unlabeled += 1
            else:
                class_counts[label] += 1
                for name in trained.models:
                    _count_confusion(confusion[name], label, int(predictions[name][j]))
            if parse_url(url)[2] in trained.source_hostnames:
                overlapping_hosts += 1
            if len(trained.models) > 1:
                majority = int(sum(int(predictions[name][j]) for name in trained.models) >= (len(trained.models) // 2 + 1))
                for name in trained.models:
                    pairs[name] += int(int(predictions[name][j]) == majority)
            result = (url, label, *(int(predictions[name][j]) for name in trained.models))
            if len(preview) < PREVIEW_ROWS:
                preview.append(result)
            if writer:
                names = ["PHISHING" if value else "LEGITIMATE" for value in result[2:]]
                writer.writerow([url, "" if label is None else label,
                                 *(frame.iloc[j][feature] for feature in FEATURE_NAMES),
                                 *names])

    batch = []
    try:
        source_entries = entries_override if entries_override is not None else read_csv_entries(file_path)
        for url, label in source_entries:
            try:
                parse_url(url)
            except ValueError:
                rejected += 1
                continue
            batch.append((url, label))
            if len(batch) >= BATCH_SIZE:
                process(batch)
                batch = []
        process(batch)
    finally:
        if output_handle:
            output_handle.close()
    if not scanned:
        raise ValueError("No valid URL records were found in the CSV")

    both_classes = class_counts[0] > 0 and class_counts[1] > 0
    independent = overlapping_hosts == 0 and Path(file_path).resolve() != Path(trained.train_source)
    evaluable = both_classes
    if not both_classes:
        status = "INSUFFICIENT LABELED CLASSES: metrics unavailable; need benign and phishing labels"
    else:
        qualifiers = []
        if unlabeled:
            qualifiers.append(f"partial labels; scored {class_counts[0] + class_counts[1]:,} labeled URLs")
        if not independent:
            qualifiers.append("training-source hostname overlap; scores may be optimistic")
        qualifiers.append("source labels not independently audited")
        if evaluation_note:
            qualifiers.append(evaluation_note)
        status = "METRICS ON LABELED ROWS (" + "; ".join(qualifiers) + ")"
    rows = []
    for name in trained.models:
        record = {
            "dataset": Path(file_path).name, "run": run_number, "model": name,
            "scanned": scanned, "rejected": rejected,
            "source_benign": class_counts[0], "source_phishing": class_counts[1],
            "evaluated_labeled_records": class_counts[0] + class_counts[1] if evaluable else 0,
            "unlabeled": unlabeled, "overlap_records": overlapping_hosts,
            "majority_vote_agreement": pairs[name] / scanned if len(trained.models) > 1 else None,
            "model_ms_per_url": latency_ms[name] / scanned,
            "feature_ms_per_url_shared": latency_ms["feature_total"] / scanned,
            "evaluation_status": status,
        }
        record["predicted_phishing"] = positive[name]
        record["predicted_legitimate"] = scanned - positive[name]
        if evaluable:
            record.update(metrics_from_confusion(**{k.lower(): confusion[name][k] for k in ("TN", "FP", "FN", "TP")}))
        else:
            record.update({k: None for k in ("TN", "FP", "FN", "TP", "accuracy", "precision", "recall", "f1", "fpr", "fnr")})
        rows.append(record)
    wall_ms = (time.perf_counter() - started) * 1000 / scanned
    for record in rows:
        record["total_scan_wall_ms_per_url_shared"] = wall_ms
    return rows, preview, status


def evaluation_csv_for(selected_path):
    """Use the local labeled evaluation counterpart for the known raw sources.

    URLhaus and verified_online are phishing-only feeds, so their benchmark
    counterparts include a balanced proxy-negative sample. The rank lists use
    their locally prepared label files. This keeps evaluation labels explicit
    and avoids silently assigning labels to arbitrary unlabeled CSVs.
    """
    path = Path(selected_path)
    stem = path.stem.lower()
    folder = path.parent
    candidates = {
        "urlhaus.abuse.ch": "urlhaus_benchmark_labeled.csv",
        "urlhaus_url_label": "urlhaus_benchmark_labeled.csv",
        "verified_online": "verified_online_benchmark_labeled.csv",
        "top-1m": "top-1m_url_label.csv",
        "tranco_64x5x": "tranco_64X5X_url_label.csv",
        "majestic_million": "majestic_million_url_label.csv",
        "malicious_phish": "malicious_phish_url_label.csv",
    }
    for source_stem, candidate_name in candidates.items():
        if stem == source_stem or stem.startswith(source_stem + "_"):
            candidate = folder / candidate_name
            if candidate.is_file():
                return candidate
            break
    return path


def urlhaus_benchmark_entries(selected_path):
    """Pair URLhaus positives with labeled Tranco negatives in memory."""
    source = Path(selected_path)
    positives = []
    for url, label in read_csv_entries(source):
        if label is not None and label != 1:
            continue
        try:
            host = parse_url(url)[2]
        except ValueError:
            continue
        positives.append((url, 1))
    positive_hosts = {parse_url(url)[2] for url, _ in positives}

    tranco_path = source.parent / "tranco_64X5X_url_label.csv"
    if not tranco_path.is_file():
        return None
    negatives_by_host = {}
    for url, label in read_csv_entries(tranco_path):
        if label != 0:
            continue
        try:
            host = parse_url(url)[2]
        except ValueError:
            continue
        if host not in positive_hosts:
            negatives_by_host.setdefault(host, url)
    count = min(len(positives), len(negatives_by_host))
    if not count:
        return None
    rng = random.Random(RANDOM_STATE)
    sampled_positive = positives if len(positives) == count else rng.sample(positives, count)
    sampled_negative = rng.sample(list(negatives_by_host.values()), count)
    paired = sampled_positive + [(url, 0) for url in sampled_negative]
    rng.shuffle(paired)
    return paired


def export_csv(path, records):
    if not records:
        return
    fields = list(records[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def results_dir():
    folder = Path(__file__).resolve().parent / RESULTS_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def export_training_report(trained):
    import json
    import numpy
    import pandas
    import sklearn
    import lightgbm
    import xgboost
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = results_dir() / f"training_{stamp}"
    export_csv(f"{prefix}_cv_folds.csv", trained.cv_folds)
    export_csv(f"{prefix}_cv_means.csv", trained.cv_summary)
    export_csv(f"{prefix}_holdout_metrics.csv", trained.holdout_results)
    export_csv(f"{prefix}_holdout_predictions.csv", trained.holdout_predictions)
    meta = dict(trained.metadata)
    meta["versions"] = {"python": sys.version.split()[0], "numpy": numpy.__version__,
                        "pandas": pandas.__version__, "sklearn": sklearn.__version__,
                        "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__}
    meta["model_parameters"] = {
        name: (model.get_params() if hasattr(model, "get_params") else model.estimator.get_params())
        for name, model in trained.models.items() if name != "Rule-based"
    }
    with open(f"{prefix}_protocol.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, default=str)
    # Models are saved for reproducibility and to avoid retraining at each launch.
    # Only load .joblib files you created/trust: joblib uses Python pickle.
    import joblib
    joblib.dump(trained, f"{prefix}_models.joblib", compress=3)
    return str(prefix)


def _percent(x):
    return "N/A" if x is None else f"{x * 100:.2f}%"


def _milliseconds(x):
    return "N/A" if x is None else f"{x:.6f}"


class UrlCheckerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Digital Trap | URL Phishing Checker (Corrected)")
        self.root.geometry("1190x820")
        self.root.minsize(940, 650)
        self.trained = None
        self.busy = False
        candidate = Path(__file__).resolve().parent / "malicious_phish.csv"
        self.train_file_var = tk.StringVar(value=str(candidate) if candidate.exists() else "")
        self.repeat_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Choose labeled training CSV, then Train and evaluate.")
        self._build_ui()

    def _build_ui(self):
        base = ttk.Frame(self.root, padding=12)
        base.pack(fill="both", expand=True)
        ttk.Label(base, text="Digital Trap: URL Phishing Checker", font=("Segoe UI", 17, "bold")).pack(anchor="w")
        ttk.Label(base, text="Check individual URLs and scan CSV files. Open Training & Validation to train or load the phishing detector.", wraplength=1100).pack(anchor="w", pady=(3, 7))

        self.notebook = ttk.Notebook(base)
        self.notebook.pack(fill="both", expand=True)
        checker_tab = ttk.Frame(self.notebook, padding=8)
        training_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(checker_tab, text="URL Checker")
        self.notebook.add(training_tab, text="Training & Validation")

        ttk.Button(
            checker_tab,
            text="Open Training & Validation",
            command=lambda: self.notebook.select(training_tab),
        ).pack(anchor="e", pady=(0, 5))

        training = ttk.LabelFrame(training_tab, text="Training and validation", padding=8)
        training.pack(fill="x", pady=(3, 7))
        top = ttk.Frame(training)
        top.pack(fill="x")
        ttk.Entry(top, textvariable=self.train_file_var).pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="Select labeled CSV...", command=self.pick_training_file).pack(side="left", padx=4)
        self.train_button = ttk.Button(top, text="Train and evaluate", command=self.start_training)
        self.train_button.pack(side="left")
        self.load_button = ttk.Button(top, text="Load saved models...", command=self.load_saved_models)
        self.load_button.pack(side="left", padx=(5, 0))
        self.training_note = ttk.Label(training, text="XGBoost and LightGBM train on the 12 extracted URL features only; phishing/benign labels are targets. Rule-based is a fixed baseline, not a trained model.", wraplength=1100)
        self.training_note.pack(anchor="w", pady=(5, 3))
        self.training_tree = ttk.Treeview(training, columns=("model", "cvacc", "cvf1", "testacc", "testf1", "testfpr", "testfnr"), show="headings", height=3)
        for code, text, width in (("model", "Method", 120), ("cvacc", "CV mean accuracy", 140), ("cvf1", "CV mean F1", 115), ("testacc", "Holdout accuracy", 140), ("testf1", "Holdout F1", 110), ("testfpr", "Holdout FPR", 110), ("testfnr", "Holdout FNR", 110)):
            self.training_tree.heading(code, text=text)
            self.training_tree.column(code, width=width, anchor="center")
        self.training_tree.pack(fill="x", pady=(3, 1))

        single = ttk.LabelFrame(checker_tab, text="Check one URL", padding=8)
        single.pack(fill="x", pady=5)
        single_row = ttk.Frame(single)
        single_row.pack(fill="x")
        self.url_input = ttk.Entry(single_row)
        self.url_input.pack(side="left", fill="x", expand=True)
        self.url_input.bind("<Return>", lambda _e: self.start_single())
        self.check_button = ttk.Button(single_row, text="Check URL", command=self.start_single)
        self.check_button.pack(side="left", padx=(6, 0))
        self.single_results_frame = ttk.Frame(single)
        self.single_results_frame.pack(anchor="w", fill="x", pady=(5, 1))
        self.single_verdict_labels = {}
        for model_name in ("Rule-based", "XGBoost", "LightGBM"):
            row = ttk.Frame(self.single_results_frame)
            row.pack(anchor="w", fill="x", pady=1)
            ttk.Label(row, text=f"{model_name}:", width=14).pack(side="left")
            verdict_label = ttk.Label(row, text="Train models first.")
            verdict_label.pack(side="left")
            self.single_verdict_labels[model_name] = verdict_label
        self.single_details = ttk.Label(single, text="", wraplength=1100, justify="left")
        self.single_details.pack(anchor="w", pady=(3, 1))

        scanning = ttk.LabelFrame(checker_tab, text="Scan CSV / repeated benchmarking", padding=8)
        scanning.pack(fill="both", expand=True, pady=5)
        tools_row = ttk.Frame(scanning)
        tools_row.pack(fill="x")
        self.scan_button = ttk.Button(tools_row, text="Scan CSV...", command=self.pick_scan_file)
        self.scan_button.pack(side="left")
        ttk.Checkbutton(tools_row, text="Run three times (A, B, C)", variable=self.repeat_var).pack(side="left", padx=10)
        ttk.Label(tools_row, text="Full results exported automatically; only first 250 URLs shown.").pack(side="left", padx=8)
        self.scan_details = ttk.Label(scanning, text="No CSV has been scanned yet.", wraplength=1100)
        self.scan_details.pack(anchor="w", pady=(5, 3))

        columns = ("url", "reference", "rules", "xgb", "lgb")
        preview_frame = ttk.Frame(scanning)
        preview_frame.pack(fill="both", expand=True)
        self.preview_tree = ttk.Treeview(preview_frame, columns=columns, show="headings", height=8)
        self.preview_tree.tag_configure("phishing", foreground="#b00020")
        self.preview_tree.tag_configure("legitimate", foreground="#176b35")
        for c, text, width in (("url", "URL (preview)", 510), ("reference", "Source label", 120), ("rules", "Rule-based", 110), ("xgb", "XGBoost", 110), ("lgb", "LightGBM", 110)):
            self.preview_tree.heading(c, text=text)
            self.preview_tree.column(c, width=width, minwidth=85)
        self.preview_tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(preview_frame, orient="vertical", command=self.preview_tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.preview_tree.configure(yscrollcommand=scrollbar.set)

        metric_columns = ("dataset", "run", "method", "phishing", "legitimate", "accuracy", "precision", "recall", "f1", "fpr", "fnr", "latency")
        scan_table_frame = ttk.Frame(scanning)
        scan_table_frame.pack(fill="x", pady=(8, 1))
        self.scan_table = ttk.Treeview(scan_table_frame, columns=metric_columns, show="headings", height=9)
        for c, title, width in (("dataset", "Dataset", 155), ("run", "Run", 55), ("method", "Method", 105), ("phishing", "Predicted phishing", 125),
                                ("legitimate", "Predicted legitimate", 140),
                                ("accuracy", "Accuracy", 90), ("precision", "Precision", 90), ("recall", "Recall", 90),
                                ("f1", "F1-score", 85), ("fpr", "False positive rate", 125),
                                ("fnr", "False negative rate", 125), ("latency", "Model ms/URL", 115)):
            self.scan_table.heading(c, text=title)
            self.scan_table.column(c, width=width, anchor="center")
        self.scan_table.pack(fill="x", expand=True)
        scan_xscroll = ttk.Scrollbar(scan_table_frame, orient="horizontal", command=self.scan_table.xview)
        scan_xscroll.pack(fill="x")
        self.scan_table.configure(xscrollcommand=scan_xscroll.set)
        ttk.Label(scanning, text="Classification predictions (PHISHING or LEGITIMATE) are available for every valid URL in the preview and predictions export. Accuracy, precision, recall, F1, FPR, and FNR require reference labels and both classes. The predictions export includes the 12 extracted URL features. Partial labels and training-source hostname overlap are disclosed; overlap can make scores optimistic. Model latency excludes shared feature extraction.", wraplength=1100).pack(anchor="w", pady=(2, 0))
        status = ttk.Label(base, textvariable=self.status_var, wraplength=1100, foreground="#225d80")
        status.pack(anchor="w", pady=6)

    def _set_busy(self, busy):
        self.busy = busy
        for widget in (self.train_button, self.load_button, self.scan_button, self.check_button):
            widget.configure(state="disabled" if busy else "normal")

    def pick_training_file(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path:
            self.train_file_var.set(path)

    def load_saved_models(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="Select a trusted model bundle created by Digital Trap",
            filetypes=[("Digital Trap model bundle", "*_models.joblib"), ("Joblib files", "*.joblib")],
        )
        if not path:
            return
        try:
            import joblib
            model = joblib.load(path)  # never load files from untrusted sources
            if not isinstance(model, TrainedSystem) or not model.models:
                raise ValueError("This is not a Digital Trap model bundle")
        except Exception as error:
            messagebox.showerror("Cannot load model", str(error))
            return
        self._train_done(model, f"Loaded: {path}")

    def start_training(self):
        if self.busy:
            return
        path = self.train_file_var.get().strip()
        if not Path(path).is_file():
            messagebox.showerror("Training data required", "Choose an existing labeled CSV file (phishing and benign).")
            return
        self._set_busy(True)
        self.status_var.set("Training, 5-fold validation and independent holdout evaluation in progress...")
        threading.Thread(target=self._train_worker, args=(path,), daemon=True).start()

    def _train_worker(self, path):
        try:
            trained = train_and_evaluate(path)
            report = export_training_report(trained)
        except Exception as error:
            self.root.after(0, self._task_failed, "Training", str(error))
            return
        self.root.after(0, self._train_done, trained, report)

    def _train_done(self, trained, report):
        self.trained = trained
        self.training_tree.delete(*self.training_tree.get_children())
        for cv in trained.cv_summary:
            ho = next(r for r in trained.holdout_results if r["model"] == cv["model"])
            self.training_tree.insert("", "end", values=(cv["model"], _percent(cv["accuracy_mean"]),
                _percent(cv["f1_mean"]), _percent(ho["accuracy"]),
                _percent(ho["f1"]), _percent(ho["fpr"]), _percent(ho["fnr"])))
        info = trained.metadata
        self.training_note.config(text=(
            f"Training: {info['train_rows']:,} rows (phishing={info['train_phishing']:,}, benign={info['train_benign']:,}); "
            f"held-out test: {info['holdout_rows']:,} rows. Hostname-grouped; 5 training folds. "
            "Scores use source-provided labels (not independently audited)."
        ))
        self.status_var.set(f"Models ready. CV, holdout, model bundle and protocol exported: {report}_* (.csv, .json, .joblib)")
        self._set_busy(False)

    def start_single(self):
        if self.busy:
            return
        if self.trained is None:
            messagebox.showwarning("Train first", "Train or load a detector first.")
            return
        raw = self.url_input.get().strip()
        try:
            one = features_frame([raw])
            features = extract_12_features(raw)
        except ValueError as error:
            messagebox.showerror("Invalid URL", str(error))
            return
        results = {name: int(model.predict(one)[0]) for name, model in self.trained.models.items()}
        verdict = lambda x: "PHISHING" if x else "LEGITIMATE"
        # Standalone single-URL timing includes feature extraction and DataFrame
        # conversion; warmups are not included in the measured trials.
        import numpy as np
        timing = []
        for name, model in self.trained.models.items():
            for _ in range(3):
                model.predict(features_frame([raw]))
            samples = []
            for _ in range(25):
                start = time.perf_counter()
                model.predict(features_frame([raw]))
                samples.append((time.perf_counter() - start) * 1000)
            timing.append(f"{name}: median {np.median(samples):.3f} ms, p95 {np.percentile(samples, 95):.3f} ms")
        score, reasons = self.trained.models["Rule-based"].explain_single(features)
        note = f"Rule score: {score}/5. Triggers: {', '.join(reasons) if reasons else 'none'}."
        for name, value in results.items():
            self.single_verdict_labels[name].config(
                text=verdict(value),
                foreground="#b00020" if value else "#176b35",
            )
        self.single_details.config(text=(note + "\n"
            "Single-URL processing time (25 trials per method, includes feature extraction): "
            + "; ".join(timing)
            + "\nPredictions are not confirmed URL safety; interactive UI rendering is excluded."))

    def pick_scan_file(self):
        if self.busy:
            return
        if self.trained is None:
            messagebox.showwarning("Train first", "Train models before scanning a CSV.")
            return
        paths = filedialog.askopenfilenames(title="Select one or more CSV files", filetypes=[("CSV files", "*.csv")])
        if not paths:
            return
        repeats = 3 if self.repeat_var.get() else 1
        self._set_busy(True)
        self.scan_details.config(text=f"Scanning {len(paths)} CSV file(s), {repeats} run(s) each...")
        threading.Thread(target=self._scan_worker, args=(paths, repeats), daemon=True).start()

    def _scan_worker(self, paths, repeats):
        try:
            output_rows = []
            preview = []
            summaries = []
            output_prefixes = []
            statuses = []
            for path in paths:
                selected_path = Path(path)
                is_urlhaus = selected_path.stem.lower().startswith(("urlhaus",))
                paired_entries = urlhaus_benchmark_entries(path) if is_urlhaus else None
                evaluation_path = evaluation_csv_for(path) if paired_entries is None else selected_path
                evaluation_note = (
                    "balanced proxy negatives sampled from Tranco-labeled rows"
                    if paired_entries is not None else None
                )
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                prefix = results_dir() / f"{Path(path).stem}_{stamp}"
                output_prefixes.append(str(prefix))
                file_rows = []
                for run in range(1, repeats + 1):
                    pred_file = f"{prefix}_predictions_runA.csv" if run == 1 else None
                    rows, shown, status = scan_csv_once(
                        evaluation_path, self.trained, run, pred_file,
                        entries_override=paired_entries, evaluation_note=evaluation_note,
                    )
                    file_rows.extend(rows)
                    if run == 1:
                        if not preview:
                            preview = shown
                        if paired_entries is not None:
                            statuses.append(
                                f"{Path(path).name} evaluated with balanced Tranco proxy negatives: {status}"
                            )
                        elif evaluation_path.resolve() != Path(path).resolve():
                            statuses.append(
                                f"{Path(path).name} evaluated with {evaluation_path.name}: {status}"
                            )
                        else:
                            statuses.append(f"{Path(path).name}: {status}")
                export_csv(f"{prefix}_run_metrics.csv", file_rows)
                file_summaries = []
                for name in self.trained.models:
                    vals = [r["model_ms_per_url"] for r in file_rows if r["model"] == name]
                    mean, sd = _mean_std(vals)
                    file_summaries.append({"dataset": Path(path).name, "model": name, "runs": repeats,
                                           "latency_mean_ms_per_url": mean,
                                           "latency_sample_sd_ms_per_url": sd})
                export_csv(f"{prefix}_latency_summary.csv", file_summaries)
                summaries.extend(file_summaries)
                output_rows.extend(file_rows)
        except Exception as error:
            self.root.after(0, self._task_failed, "Scan", str(error))
            return
        self.root.after(0, self._scan_done, paths, output_rows, preview, statuses, output_prefixes, summaries)

    def _scan_done(self, paths, output_rows, preview, statuses, prefixes, summaries):
        model_names = list(self.trained.models)
        preview_columns = ("url", "reference", *(f"model_{i}" for i in range(len(model_names))))
        self.preview_tree.configure(columns=preview_columns)
        self.preview_tree.heading("url", text="URL (preview)")
        self.preview_tree.heading("reference", text="Source label")
        self.preview_tree.column("url", width=510, minwidth=85)
        self.preview_tree.column("reference", width=120, minwidth=85)
        for i, name in enumerate(model_names):
            col = f"model_{i}"
            self.preview_tree.heading(col, text=name)
            self.preview_tree.column(col, width=150, minwidth=85)
        self.preview_tree.delete(*self.preview_tree.get_children())
        for row in preview:
            url, label, *predictions = row
            prediction_names = ["PHISHING" if value else "LEGITIMATE" for value in predictions]
            majority_is_phishing = sum(int(value) for value in predictions) >= (len(predictions) // 2 + 1)
            self.preview_tree.insert("", "end", values=(url,
                "N/A" if label is None else ("PHISHING" if label else "LEGITIMATE"),
                *prediction_names), tags=("phishing" if majority_is_phishing else "legitimate",))
        self.scan_table.delete(*self.scan_table.get_children())
        self.scan_table.heading("phishing", text="Predicted phishing")
        self.scan_table.heading("legitimate", text="Predicted legitimate")
        for record in output_rows:
            positive_count = record["predicted_phishing"]
            negative_count = record["predicted_legitimate"]
            self.scan_table.insert("", "end", values=(record["dataset"], record["run"], record["model"],
                f"{positive_count:,}", f"{negative_count:,}", _percent(record["accuracy"]),
                _percent(record["precision"]), _percent(record["recall"]), _percent(record["f1"]),
                _percent(record["fpr"]), _percent(record["fnr"]), _milliseconds(record["model_ms_per_url"])))
        path = paths[0]
        status = " | ".join(statuses)
        prefix = "; ".join(prefixes)
        first = output_rows[0]
        means = "; ".join(f"{r['model']} {_milliseconds(r['latency_mean_ms_per_url'])} ± {_milliseconds(r['latency_sample_sd_ms_per_url'])}" for r in summaries)
        self.scan_details.config(text=(
            f"{Path(path).name}: {first['scanned']:,} URLs/run, skipped {first['rejected']:,}; "
            f"{status}. Model latency mean ± sample SD (ms/URL): {means}."
        ))
        self.status_var.set(f"Run metrics, latency summary and first-run predictions exported: {prefix}_*.csv")
        self._set_busy(False)

    def _task_failed(self, task, error):
        self.status_var.set(f"{task} failed: {error}")
        self._set_busy(False)
        if task == "Training" and "must contain both phishing AND benign labels" in error:
            error = (
                "This CSV does not contain both phishing and benign training labels.\n\n"
                "Choose malicious_phish.csv in the Training section, or load a saved model. "
                "After a model is ready, use Scan CSV for majestic_million.csv and other "
                "unlabeled lists. Their classifications are predicted from URL features; "
                "labels are not required for predictions."
            )
        messagebox.showerror(f"{task} failed", error)


def _smoke_test():
    """Fast, dependency-light regression tests for preprocessing and metrics."""
    import pandas as pd
    assert extract_12_features("example.com")["is_https"] == 0
    assert extract_12_features("https://example.com")["is_https"] == 1
    assert extract_12_features("http://127.0.0.1/login")["has_ip"] == 1
    assert extract_12_features("https://пример.рф")["has_CYRILLIC"] == 1
    assert normalized_url("https://example.com/a") == normalized_url("http://example.com/a")
    m = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1])
    assert m["fpr"] == 0.5 and m["fnr"] == 0.5
    assert metrics_from_confusion(0, 0, 1, 9)["fpr"] is None
    engine = StaticRuleEngine()
    data = pd.DataFrame([extract_12_features(x) for x in ("https://example.com", "http://1.2.3.4/login", "example.com")])
    assert engine.predict(data).tolist() == [engine.predict_single(row) for _, row in data.iterrows()]
    print("Smoke tests passed: URL parsing, HTTPS, IP, Cyrillic, FPR/FNR, rule predictions")


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        _smoke_test()
    else:
        root = tk.Tk()
        UrlCheckerApp(root)
        root.mainloop()
