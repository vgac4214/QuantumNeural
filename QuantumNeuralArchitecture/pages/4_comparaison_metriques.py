import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add utils directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import utility modules
from utils.data_loader import load_training_results, load_neural_network_modules
from utils.metrics import load_reference_metrics, calculate_model_performance, compare_metrics, format_metrics_dataframe, generate_performance_report
from utils.visualization import visualize_metrics_comparison

# Set page config
st.set_page_config(
    page_title="Comparaison des Métriques",
    page_icon="📊",
    layout="wide"
)

# Language selection
languages = {
    "Français": "fr",
    "English": "en"
}
lang = st.sidebar.selectbox(
    "Langue / Language",
    list(languages.keys()),
    index=0
)

lang_code = languages[lang]

# Translations dictionary
translations = {
    "title": {
        "fr": "Comparaison des Métriques de Performance",
        "en": "Performance Metrics Comparison"
    },
    "description": {
        "fr": """
        Cette page vous permet de comparer les métriques de performance du modèle avec les métriques de référence.
        Vous pouvez visualiser les différences et générer un rapport de performance.
        """,
        "en": """
        This page allows you to compare the model's performance metrics with the reference metrics.
        You can visualize the differences and generate a performance report.
        """
    },
    "module": {
        "fr": "Module",
        "en": "Module"
    },
    "reference_metrics": {
        "fr": "Métriques de Référence",
        "en": "Reference Metrics"
    },
    "actual_metrics": {
        "fr": "Métriques Actuelles",
        "en": "Actual Metrics"
    },
    "comparison": {
        "fr": "Comparaison",
        "en": "Comparison"
    },
    "metric": {
        "fr": "Métrique",
        "en": "Metric"
    },
    "actual": {
        "fr": "Actuel",
        "en": "Actual"
    },
    "reference": {
        "fr": "Référence",
        "en": "Reference"
    },
    "difference": {
        "fr": "Différence",
        "en": "Difference"
    },
    "percentage": {
        "fr": "Pourcentage",
        "en": "Percentage"
    },
    "performance_report": {
        "fr": "Rapport de Performance",
        "en": "Performance Report"
    },
    "overall_score": {
        "fr": "Score Global",
        "en": "Overall Score"
    },
    "summary": {
        "fr": "Résumé",
        "en": "Summary"
    },
    "total_metrics": {
        "fr": "Métriques totales",
        "en": "Total metrics"
    },
    "improved_metrics": {
        "fr": "Métriques améliorées",
        "en": "Improved metrics"
    },
    "degraded_metrics": {
        "fr": "Métriques dégradées",
        "en": "Degraded metrics"
    },
    "unchanged_metrics": {
        "fr": "Métriques inchangées",
        "en": "Unchanged metrics"
    },
    "no_modules": {
        "fr": "Aucun module de réseau neuronal trouvé",
        "en": "No neural network modules found"
    },
    "metrics_comparison": {
        "fr": "Comparaison des Métriques",
        "en": "Metrics Comparison"
    },
    "custom_module": {
        "fr": "Module personnalisé",
        "en": "Custom module"
    }
}

# Main page content
st.title(translations["title"][lang_code])
st.markdown(translations["description"][lang_code])

# Load neural network modules
modules = load_neural_network_modules()

if not modules:
    st.warning(translations["no_modules"][lang_code])
    
    # Add an option for a custom module
    modules = {translations["custom_module"][lang_code]: ""}

# Module selection
selected_module_name = st.selectbox(
    translations["module"][lang_code],
    list(modules.keys())
)

# If custom module, ask for path
if selected_module_name == translations["custom_module"][lang_code]:
    selected_module_path = st.text_input("Chemin du module", "")
else:
    selected_module_path = modules[selected_module_name]

# Load reference metrics
reference_metrics = load_reference_metrics()

# Calculate actual metrics
if selected_module_path and os.path.exists(selected_module_path):
    actual_metrics = calculate_model_performance(selected_module_path)
else:
    # Use training results as actual metrics if available, otherwise use sample metrics
    training_results = load_training_results()
    if training_results:
        actual_metrics = training_results
    else:
        actual_metrics = {
            'accuracy': 90.2,
            'self_organization': 85.7,
            'generalization': 81.5,
            'complexity': 71.2
        }

# Compare metrics
metrics_comparison = compare_metrics(actual_metrics, reference_metrics)

# Display reference metrics
st.header(translations["reference_metrics"][lang_code])
ref_cols = st.columns(4)
ref_cols[0].metric("Précision", f"{reference_metrics.get('accuracy', 'N/A')}%")
ref_cols[1].metric("Auto-organisation", f"{reference_metrics.get('self_organization', 'N/A')}%")
ref_cols[2].metric("Généralisation", f"{reference_metrics.get('generalization', 'N/A')}%")
ref_cols[3].metric("Complexité", f"{reference_metrics.get('complexity', 'N/A')}")

# Display actual metrics
st.header(translations["actual_metrics"][lang_code])
act_cols = st.columns(4)
act_cols[0].metric("Précision", f"{actual_metrics.get('accuracy', 'N/A')}%")
act_cols[1].metric("Auto-organisation", f"{actual_metrics.get('self_organization', 'N/A')}%")
act_cols[2].metric("Généralisation", f"{actual_metrics.get('generalization', 'N/A')}%")
act_cols[3].metric("Complexité", f"{actual_metrics.get('complexity', 'N/A')}")

# Display metrics comparison
st.header(translations["metrics_comparison"][lang_code])

# Visualize comparison
fig = visualize_metrics_comparison(actual_metrics, reference_metrics)
if fig:
    st.pyplot(fig)

# Display comparison table
st.subheader(translations["comparison"][lang_code])
comparison_df = format_metrics_dataframe(metrics_comparison)
st.dataframe(comparison_df)

# Generate and display performance report
st.header(translations["performance_report"][lang_code])
report = generate_performance_report(selected_module_path)

# Display overall score
st.metric(translations["overall_score"][lang_code], f"{report['overall_score']:.2f}%")

# Display summary
st.subheader(translations["summary"][lang_code])
summary = report["summary"]
sum_cols = st.columns(4)
sum_cols[0].metric(translations["total_metrics"][lang_code], summary["total_metrics"])
sum_cols[1].metric(translations["improved_metrics"][lang_code], summary["improved_metrics"])
sum_cols[2].metric(translations["degraded_metrics"][lang_code], summary["degraded_metrics"])
sum_cols[3].metric(translations["unchanged_metrics"][lang_code], summary["unchanged_metrics"])

# Display detailed report
with st.expander("Rapport détaillé"):
    for metric, values in report["metrics_comparison"].items():
        st.markdown(f"### {metric.capitalize()}")
        
        col1, col2, col3 = st.columns(3)
        
        col1.markdown(f"**{translations['actual'][lang_code]}:** {values['actual']}")
        col2.markdown(f"**{translations['reference'][lang_code]}:** {values['reference']}")
        
        # Determine if metric is better or worse
        if values['difference'] > 0:
            col3.markdown(f"**{translations['difference'][lang_code]}:** +{values['difference']} 🔼")
        elif values['difference'] < 0:
            col3.markdown(f"**{translations['difference'][lang_code]}:** {values['difference']} 🔽")
        else:
            col3.markdown(f"**{translations['difference'][lang_code]}:** {values['difference']} ◀▶")
        
        # Progress bar for percentage of reference
        if values['reference'] != 0:
            percentage = min(values['actual'] / values['reference'], 2.0) * 100
            st.progress(min(percentage / 100, 1.0))
            st.text(f"{percentage:.1f}% of reference value")
        
        st.markdown("---")
