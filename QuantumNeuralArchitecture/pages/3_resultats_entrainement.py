import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add utils directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import utility modules
from utils.data_loader import load_training_results, load_training_logs
from utils.visualization import visualize_training_progress

# Set page config
st.set_page_config(
    page_title="Résultats d'Entraînement",
    page_icon="📈",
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
        "fr": "Résultats d'Entraînement du Réseau Neuronal",
        "en": "Neural Network Training Results"
    },
    "description": {
        "fr": """
        Cette page affiche les résultats d'entraînement du réseau neuronal quantique sur les puzzles ARC.
        Vous pouvez visualiser les métriques d'entraînement et les journaux d'entraînement.
        """,
        "en": """
        This page displays the training results of the quantum neural network on ARC puzzles.
        You can visualize training metrics and training logs.
        """
    },
    "training_metrics": {
        "fr": "Métriques d'Entraînement",
        "en": "Training Metrics"
    },
    "training_logs": {
        "fr": "Journaux d'Entraînement",
        "en": "Training Logs"
    },
    "accuracy": {
        "fr": "Précision",
        "en": "Accuracy"
    },
    "loss": {
        "fr": "Perte",
        "en": "Loss"
    },
    "epoch": {
        "fr": "Époque",
        "en": "Epoch"
    },
    "no_results": {
        "fr": "Aucun résultat d'entraînement trouvé",
        "en": "No training results found"
    },
    "no_logs": {
        "fr": "Aucun journal d'entraînement trouvé",
        "en": "No training logs found"
    },
    "progress": {
        "fr": "Progression de l'Entraînement",
        "en": "Training Progress"
    },
    "final_metrics": {
        "fr": "Métriques Finales",
        "en": "Final Metrics"
    },
    "logs_table": {
        "fr": "Table des Journaux",
        "en": "Logs Table"
    }
}

# Main page content
st.title(translations["title"][lang_code])
st.markdown(translations["description"][lang_code])

# Load training results
training_results = load_training_results()

# Load training logs
training_logs = load_training_logs()

# Display training metrics
st.header(translations["training_metrics"][lang_code])

if not training_results:
    st.warning(translations["no_results"][lang_code])
    
    # Display sample metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(translations["accuracy"][lang_code], "92.58%")
    col2.metric("Auto-organisation", "87.3%")
    col3.metric("Généralisation", "83.9%")
    col4.metric("Complexité", "68.5")
else:
    # Display metrics in a dashboard
    metrics_to_display = [
        ("accuracy", translations["accuracy"][lang_code], "%"),
        ("self_organization", "Auto-organisation", "%"),
        ("generalization", "Généralisation", "%"),
        ("complexity", "Complexité", "")
    ]
    
    # Create columns for metrics
    cols = st.columns(len(metrics_to_display))
    for i, (key, label, unit) in enumerate(metrics_to_display):
        value = training_results.get(key, "N/A")
        if isinstance(value, (int, float)):
            if unit == "%":
                value_str = f"{value}{unit}"
            else:
                value_str = f"{value}"
        else:
            value_str = value
            
        cols[i].metric(label, value_str)

# Display training progress
st.header(translations["progress"][lang_code])

if not training_logs:
    st.warning(translations["no_logs"][lang_code])
    
    # Create a sample training progress chart
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = np.arange(1, 51)
    loss = 1.0 * np.exp(-0.05 * epochs) + 0.1 * np.random.random(50)
    accuracy = 0.5 + 0.4 * (1 - np.exp(-0.05 * epochs)) + 0.05 * np.random.random(50)
    
    ax.plot(epochs, loss, 'b-', label='Loss')
    ax2 = ax.twinx()
    ax2.plot(epochs, accuracy, 'r-', label='Accuracy')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss', color='b')
    ax2.set_ylabel('Accuracy', color='r')
    ax.set_title('Évolution de l\'entraînement (exemple)')
    
    # Add legend
    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center right')
    
    st.pyplot(fig)
else:
    # Visualize training progress
    fig = visualize_training_progress(training_logs)
    if fig:
        st.pyplot(fig)
    
    # Display logs in a table
    st.subheader(translations["logs_table"][lang_code])
    
    # Convert logs to DataFrame
    logs_df = pd.DataFrame(training_logs)
    if not logs_df.empty:
        st.dataframe(logs_df)
    else:
        st.info("Les journaux d'entraînement sont disponibles mais ne peuvent pas être affichés dans un tableau.")
        
        # Display raw logs
        with st.expander("Journaux bruts"):
            for i, log in enumerate(training_logs):
                st.text(f"{i+1}: {log}")
