import os
import time
import joblib
import pandas as pd
import streamlit as st

from train_models import (
    FEATURES,
    calculate_metrics,
    extract_features,
    rule_based_prediction
)


st.set_page_config(
    page_title="Digital Trap",
    page_icon="🔎",
    layout="wide"
)


APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "artifacts", "models.joblib")


@st.cache_resource
def load_models():
    if not os.path.exists(MODEL_PATH):
        return None

    model_data = joblib.load(MODEL_PATH)
    if not isinstance(model_data, dict) or not isinstance(
        model_data.get("models"), dict
    ):
        raise ValueError(
            "The saved model file has an unexpected format. "
            "Run train_models.py again to rebuild artifacts/models.joblib."
        )
    return model_data


def predict_url(url, model_data):
    features = extract_features(url)

    input_df = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    start_time = time.perf_counter()

    rule_prediction = rule_based_prediction(features)

    rule_time = (time.perf_counter() - start_time) * 1000

    results = {
        "Rule-Based": {
            "prediction": rule_prediction,
            "latency_ms": rule_time
        }
    }

    for name, model in model_data["models"].items():
        start_time = time.perf_counter()

        prediction = int(model.predict(input_df)[0])

        latency = (time.perf_counter() - start_time) * 1000

        results[name] = {
            "prediction": prediction,
            "latency_ms": latency
        }

    return features, results


def predict_urls_batch(urls, model_data):
    """Extract URL features once and predict each model in vectorized calls."""
    feature_rows = [extract_features(url) for url in urls]
    feature_df = pd.DataFrame(feature_rows, columns=FEATURES)

    latency_ms = {}
    start_time = time.perf_counter()
    batch_predictions = {
        "Rule-Based": [
            rule_based_prediction(features) for features in feature_rows
        ]
    }
    latency_ms["Rule-Based"] = (
        (time.perf_counter() - start_time) * 1000
    )
    for name, model in model_data["models"].items():
        start_time = time.perf_counter()
        batch_predictions[name] = model.predict(feature_df)
        latency_ms[name] = (time.perf_counter() - start_time) * 1000
    return batch_predictions, latency_ms


def prediction_label(value):
    return "Phishing" if value == 1 else "Legitimate"


st.title("🔎 Digital Trap")
st.subheader("URL-Based Phishing Detection System")

st.write(
    "Compare URL predictions using Rule-Based, "
    "LightGBM, and XGBoost approaches."
)

st.warning(
    "This tool analyzes URL characteristics only. "
    "It does not visit the website, and its predictions "
    "are not a guarantee that a link is safe."
)

model_data = load_models()

if model_data is None:
    st.error(
        "Trained models were not found. "
        "Run train_models.py first."
    )
    st.stop()


tab1, tab2 = st.tabs([
    "Individual URL",
    "CSV Batch Analysis"
])


# =====================================
# INDIVIDUAL URL CHECKING
# =====================================

with tab1:

    st.header("Check an Individual URL")

    url = st.text_input(
        "Paste a URL",
        placeholder="https://example.com"
    )

    if st.button("Analyze URL", type="primary"):

        if not url.strip():
            st.error("Please enter a URL.")

        else:
            try:
                features, results = predict_url(
                    url,
                    model_data
                )

                st.success("Analysis completed.")

                st.subheader("Detection Results")

                columns = st.columns(3)

                for column, (name, result) in zip(
                    columns, results.items()
                ):
                    with column:
                        st.markdown(f"### {name}")

                        if result["prediction"] == 1:
                            st.error("Phishing")
                        else:
                            st.success("Legitimate")

                        st.metric(
                            "Prediction Latency",
                            f"{result['latency_ms']:.4f} ms"
                        )

                st.subheader("Extracted URL Features")

                feature_df = pd.DataFrame(
                    [features]
                )

                st.dataframe(
                    feature_df,
                    use_container_width=True
                )

            except Exception as error:
                st.error(f"Analysis failed: {error}")


# =====================================
# CSV BATCH ANALYSIS
# =====================================

with tab2:

    st.header("Upload a CSV File")

    st.write(
        "Upload a CSV containing a `url` column. Include a `label` column "
        "with known 0/1 labels to calculate the seven measurements."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            url_column = next(
                (
                    column for column in df.columns
                    if str(column).strip().lower() == "url"
                ),
                None
            )
            label_column = next(
                (
                    column for column in df.columns
                    if str(column).strip().lower() == "label"
                ),
                None
            )
            if url_column is None:
                st.error(
                    "Your CSV must contain a column named 'url'."
                )

            else:
                st.write("Preview of uploaded data:")
                st.dataframe(
                    df.head(),
                    use_container_width=True
                )
                ignore_labels = st.checkbox(
                    "Ignore labels and run prediction-only analysis",
                    value=label_column is None,
                    help=(
                        "When enabled, the app ignores the CSV label column "
                        "and does not calculate classification metrics."
                    )
                )
                active_label_column = (
                    None if ignore_labels else label_column
                )
                if active_label_column is None:
                    st.info(
                        "Prediction-only mode: no classification metrics "
                        "will be calculated."
                    )

                if st.button(
                    "Analyze CSV",
                    type="primary"
                ):

                    output = []
                    truth_values = []
                    prediction_values = {}
                    latency_totals_ms = {}

                    progress = st.progress(0)

                    label_map = {
                        "0": 0, "0.0": 0,
                        "1": 1, "1.0": 1,
                        "legitimate": 0, "benign": 0, "safe": 0, "good": 0,
                        "phishing": 1, "malicious": 1, "malware": 1,
                        "defacement": 1, "spam": 1, "bad": 1,
                    }
                    url_series = df[url_column].astype("string").str.strip()
                    valid_mask = (
                        url_series.notna()
                        & url_series.ne("")
                        & url_series.str.lower().ne("nan")
                    )
                    valid_url_series = url_series[valid_mask]
                    valid_urls = valid_url_series.tolist()
                    if active_label_column is not None:
                        label_series = (
                            df.loc[
                                valid_url_series.index,
                                active_label_column
                            ]
                            .astype("string")
                            .str.strip()
                            .str.lower()
                            .map(label_map)
                        )
                        valid_labels = [
                            int(label) if pd.notna(label) else None
                            for label in label_series.tolist()
                        ]
                    else:
                        valid_labels = [None] * len(valid_urls)

                    if not valid_urls:
                        raise ValueError("The uploaded CSV has no usable URLs.")

                    chunk_size = 10000
                    total_chunks = (
                        len(valid_urls) + chunk_size - 1
                    ) // chunk_size

                    for chunk_number, start in enumerate(
                        range(0, len(valid_urls), chunk_size),
                        start=1
                    ):
                        url_chunk = valid_urls[start:start + chunk_size]
                        batch_predictions, chunk_latency = predict_urls_batch(
                            url_chunk,
                            model_data
                        )
                        for name, elapsed_ms in chunk_latency.items():
                            latency_totals_ms[name] = (
                                latency_totals_ms.get(name, 0.0) + elapsed_ms
                            )
                            prediction_values.setdefault(name, [])

                        for row_index, url in enumerate(url_chunk):
                            result = {"url": url}
                            label = valid_labels[start + row_index]
                            if label is not None:
                                result["label"] = label
                                truth_values.append(label)
                            for model_name, predictions in (
                                batch_predictions.items()
                            ):
                                prediction = int(predictions[row_index])
                                if label is not None:
                                    prediction_values[model_name].append(
                                        prediction
                                    )
                                result[
                                    model_name.lower().replace("-", "_")
                                ] = prediction_label(prediction)
                            output.append(result)

                        if (
                            chunk_number % 5 == 0
                            or chunk_number == total_chunks
                        ):
                            progress.progress(chunk_number / total_chunks)

                    results_df = pd.DataFrame(output)

                    st.success("Batch analysis completed.")

                    st.subheader("Analysis Results")
                    preview_limit = 1000
                    st.caption(
                        f"Showing the first {min(len(results_df), preview_limit):,} "
                        f"of {len(results_df):,} rows. The download contains all rows."
                    )
                    st.dataframe(
                        results_df.head(preview_limit),
                        use_container_width=True
                    )

                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Results CSV",
                        data=csv_data,
                        file_name="phishing_analysis_results.csv",
                        mime="text/csv"
                    )

                    if truth_values and set(truth_values) == {0, 1}:
                        metric_rows = []
                        for model_name, predictions in prediction_values.items():
                            metrics = calculate_metrics(
                                truth_values,
                                predictions
                            )
                            metric_rows.append({
                                "model": model_name,
                                **metrics,
                                "latency_ms_per_url": (
                                    latency_totals_ms[model_name]
                                    / len(valid_urls)
                                )
                            })
                        metrics_df = pd.DataFrame(metric_rows)
                        st.subheader("Seven Batch Measurements")
                        st.dataframe(metrics_df, use_container_width=True)
                        metrics_csv = metrics_df.to_csv(
                            index=False
                        ).encode("utf-8")
                        st.download_button(
                            label="Download Seven Measurements CSV",
                            data=metrics_csv,
                            file_name="phishing_analysis_metrics.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info(
                            "The seven-measurement report needs labeled rows "
                            "from both classes (0 and 1). Predictions were "
                            "saved, but classification metrics were not computed."
                        )

        except Exception as error:
            st.error(f"CSV processing failed: {error}")
