
import os
import io
import base64
import threading
from functools import lru_cache

import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = os.path.dirname(os.path.abspath(__file__))
PLOT_LOCK = threading.RLock()


# Convert graphs into images for the Flask frontend
def graph_to_base64():
    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight",
        dpi=140
    )

    buffer.seek(0)
    image = base64.b64encode(buffer.read()).decode("utf-8")

    buffer.close()
    plt.close("all")

    return image


# Extract preprocessing pipeline and trained model
def extract_model(model):

    pipeline = model.regressor_

    preprocessor = pipeline.named_steps["pre"]
    tree_model = pipeline.named_steps["model"]

    feature_names = [
        name.removeprefix("cat__").removeprefix("num__")
        for name in preprocessor.get_feature_names_out()
    ]

    return preprocessor, tree_model, feature_names


# Cache SHAP explainer
@lru_cache(maxsize=3)
def get_explainer(tree_model):

    return shap.TreeExplainer(tree_model)


# Convert technical names into readable names
def readable_name(name):

    names = {
        "Crop": "Crop Type",
        "State_Name": "State",
        "District_Name": "District",
        "Season": "Season",
        "Crop_Year": "Crop Year",
        "Area": "Cultivated Area",

        "temp_avg_maximum_temperature":
            "Average Maximum Temperature",

        "temp_avg_minimum_temperature":
            "Average Minimum Temperature",

        "temp_high_maximum_temperature":
            "Highest Maximum Temperature",

        "temp_high_minimum_temperature":
            "Highest Minimum Temperature",

        "temp_low_maximum_temperature":
            "Lowest Maximum Temperature",

        "temp_low_minimum_temperature":
            "Lowest Minimum Temperature",

        "rainfall_actual_year_sum":
            "Annual Rainfall",

        "rainfall_actual_monthly_mean":
            "Average Monthly Rainfall",

        "rainfall_normal_year_sum":
            "Normal Annual Rainfall",

        "rainfall_deviation_year_mean":
            "Mean Rainfall Deviation",

        "rainfall_observation_count":
            "Rainfall Observation Count"
    }

    return names.get(
        name,
        name.replace("_", " ").title()
    )


# Group one-hot encoded categorical features
def get_feature_group(name):

    if name == "Crop_Year":
        return name

    if name.startswith("Crop_"):
        return "Crop"

    if name.startswith("State_Name_"):
        return "State_Name"

    if name.startswith("Season_"):
        return "Season"

    if name.startswith("District_Name_"):
        return "District_Name"

    return name


# Combine SHAP contributions for original features
def group_shap_values(values, feature_names):

    values = np.asarray(values, dtype=float)

    if values.ndim == 1:
        values = values.reshape(1, -1)

    if values.shape[1] != len(feature_names):
        raise ValueError("SHAP feature count mismatch.")

    groups = {}

    for index, name in enumerate(feature_names):

        group = get_feature_group(name)

        if group not in groups:
            groups[group] = []

        groups[group].append(index)

    grouped_names = list(groups.keys())

    grouped_values = np.column_stack([
        values[:, indices].sum(axis=1)
        for indices in groups.values()
    ])

    # Verify that grouping preserves total contributions
    if not np.allclose(
        values.sum(axis=1),
        grouped_values.sum(axis=1),
        rtol=1e-6,
        atol=1e-6
    ):
        raise ValueError(
            "Grouped SHAP contributions are inconsistent."
        )

    return grouped_values, grouped_names


# Display selected categorical values
def local_feature_label(name, X):

    label = readable_name(name)

    selected_features = [
        "Crop",
        "State_Name",
        "Season",
        "District_Name",
        "Crop_Year",
        "Area"
    ]

    if name in selected_features and name in X.columns:

        value = X.iloc[0][name]

        return f"{label}: {value}"

    return label


# Improve decimal precision in waterfall plot
def improve_waterfall_precision(ax, values):

    ordered_values = sorted(
        values,
        key=abs,
        reverse=True
    )

    annotations = []

    for text in ax.texts:

        content = text.get_text().replace("−", "-")

        if content.startswith(("+", "-")):

            try:
                float(content)
                annotations.append(text)

            except ValueError:
                pass

    annotations.sort(
        key=lambda text: text.get_position()[1],
        reverse=True
    )

    if len(annotations) == len(ordered_values):

        for text, value in zip(
            annotations,
            ordered_values
        ):
            text.set_text(f"{value:+.4f}")


# ==========================================
# LOCAL EXPLAINABLE AI
# ==========================================

def local_explanation(model, X):

    with PLOT_LOCK:

        preprocessor, tree_model, feature_names = (
            extract_model(model)
        )

        X_processed = preprocessor.transform(X)

        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()

        explainer = get_explainer(tree_model)

        shap_result = explainer(X_processed)

        grouped_values, grouped_names = group_shap_values(
            shap_result.values,
            feature_names
        )

        values = grouped_values[0]

        base_value = float(
            np.asarray(
                shap_result.base_values
            ).reshape(-1)[0]
        )

        display_names = [
            local_feature_label(name, X)
            for name in grouped_names
        ]

        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            feature_names=display_names
        )

        # 1. Waterfall plot
        shap.plots.waterfall(
            explanation,
            max_display=len(values),
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(
            12,
            max(6, len(values) * 0.45 + 2)
        )

        improve_waterfall_precision(
            fig.axes[0],
            values
        )

        waterfall = graph_to_base64()

        # 2. Top contributing features
        top_indices = np.argsort(
            np.abs(values)
        )[::-1][:5]

        contributions = []

        for index in top_indices:

            value = float(values[index])

            if value > 0:
                effect = "Increases yield"

            elif value < 0:
                effect = "Decreases yield"

            else:
                effect = "No contribution"

            contributions.append({
                "feature": display_names[index],
                "value": value,
                "effect": effect
            })

        explained_output = float(
            base_value + values.sum()
        )

        reconstructed_yield = float(
            np.expm1(explained_output)
        )

        return {
            "waterfall": waterfall,
            "contributions": contributions,
            "base_value": base_value,
            "explained_output": explained_output,
            "reconstructed_yield": reconstructed_yield
        }


# ==========================================
# GLOBAL EXPLAINABLE AI
# ==========================================

@lru_cache(maxsize=3)
def global_explanation(model, feature_columns):

    with PLOT_LOCK:

        preprocessor, tree_model, feature_names = (
            extract_model(model)
        )

        dataset_path = os.path.join(
            ROOT,
            "training_data_with_weather.csv"
        )

        dataset = pd.read_csv(
            dataset_path,
            usecols=list(feature_columns)
        )

        sample_size = min(200, len(dataset))

        if sample_size == 0:
            raise ValueError("Historical dataset is empty.")

        sample = dataset.sample(
            n=sample_size,
            random_state=42
        )

        sample = sample[list(feature_columns)]

        X_processed = preprocessor.transform(sample)

        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()

        explainer = get_explainer(tree_model)

        shap_result = explainer(X_processed)

        grouped_values, grouped_names = group_shap_values(
            shap_result.values,
            feature_names
        )

        display_names = [
            readable_name(name)
            for name in grouped_names
        ]

        # 3. Global feature importance
        importance_values = np.abs(
            grouped_values
        ).mean(axis=0)

        sorted_indices = np.argsort(
            importance_values
        )[::-1]

        sorted_names = [
            display_names[index]
            for index in sorted_indices
        ]

        sorted_values = importance_values[
            sorted_indices
        ]

        fig, ax = plt.subplots(
            figsize=(11, 8)
        )

        bars = ax.barh(
            sorted_names,
            sorted_values,
            color="#16734b"
        )

        ax.invert_yaxis()

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=5,
            fontsize=9
        )

        ax.set_xlim(
            0,
            max(float(sorted_values.max()) * 1.25, 0.001)
        )

        ax.set_xlabel(
            "Mean Absolute Grouped SHAP Value"
        )

        ax.set_title(
            "Global Feature Importance",
            fontsize=15,
            fontweight="bold"
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.25
        )

        plt.tight_layout()

        importance = graph_to_base64()

        return {
            "importance": importance,
            "sample_size": sample_size
        }
