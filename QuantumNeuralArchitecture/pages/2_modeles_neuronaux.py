import streamlit as st
import os
import sys
import numpy as np
import pandas as pd

# Add utils directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import utility modules
from utils.data_loader import load_neural_network_modules
from utils.model_analyzer import analyze_model, extract_model_architecture, get_model_summary
from utils.visualization import visualize_model_architecture

# Set page config
st.set_page_config(
    page_title="Modèles Neuronaux",
    page_icon="🧠",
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
        "fr": "Analyse des Modèles de Réseaux Neuronaux Quantiques",
        "en": "Quantum Neural Network Model Analysis"
    },
    "description": {
        "fr": """
        Cette page vous permet d'analyser les modèles de réseaux neuronaux quantiques utilisés 
        pour résoudre les puzzles ARC. Sélectionnez un module pour visualiser son architecture 
        et ses caractéristiques.
        """,
        "en": """
        This page allows you to analyze the quantum neural network models used to solve ARC puzzles.
        Select a module to visualize its architecture and characteristics.
        """
    },
    "module": {
        "fr": "Module",
        "en": "Module"
    },
    "no_modules": {
        "fr": "Aucun module de réseau neuronal trouvé",
        "en": "No neural network modules found"
    },
    "architecture": {
        "fr": "Architecture du Modèle",
        "en": "Model Architecture"
    },
    "summary": {
        "fr": "Résumé du Modèle",
        "en": "Model Summary"
    },
    "source_code": {
        "fr": "Code Source",
        "en": "Source Code"
    },
    "name": {
        "fr": "Nom",
        "en": "Name"
    },
    "type": {
        "fr": "Type",
        "en": "Type"
    },
    "loc": {
        "fr": "Lignes de code",
        "en": "Lines of code"
    },
    "complexity": {
        "fr": "Complexité",
        "en": "Complexity"
    },
    "functions": {
        "fr": "Fonctions",
        "en": "Functions"
    },
    "classes": {
        "fr": "Classes",
        "en": "Classes"
    },
    "imports": {
        "fr": "Imports",
        "en": "Imports"
    },
    "quantum_elements": {
        "fr": "Éléments quantiques",
        "en": "Quantum elements"
    },
    "model_details": {
        "fr": "Détails du Modèle",
        "en": "Model Details"
    },
    "model_components": {
        "fr": "Composants du Modèle",
        "en": "Model Components"
    }
}

# Main page content
st.title(translations["title"][lang_code])
st.markdown(translations["description"][lang_code])

# Load neural network modules
modules = load_neural_network_modules()

if not modules:
    st.warning(translations["no_modules"][lang_code])
    
    # Offer to analyze modules at specific paths
    with st.expander("Analyser un module à un chemin spécifique"):
        custom_path = st.text_input("Chemin du module", "")
        if custom_path and os.path.exists(custom_path):
            modules = {"custom": custom_path}
        elif custom_path:
            st.error(f"Le fichier {custom_path} n'existe pas.")
    
    # Show sample architecture if no modules are found
    if not modules:
        st.subheader(translations["architecture"][lang_code])
        fig = visualize_model_architecture()
        st.pyplot(fig)

if modules:
    # Module selection
    selected_module_name = st.selectbox(
        translations["module"][lang_code],
        list(modules.keys())
    )
    
    selected_module_path = modules[selected_module_name]
    
    # Analyze module
    model_info = analyze_model(selected_module_path)
    
    if model_info:
        # Display model architecture
        st.header(translations["architecture"][lang_code])
        
        architecture = extract_model_architecture(selected_module_path)
        if architecture:
            fig = visualize_model_architecture(architecture)
            st.pyplot(fig)
        
        # Display model summary
        st.header(translations["summary"][lang_code])
        
        summary = get_model_summary(selected_module_path)
        
        if summary:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**{translations['name'][lang_code]}:** {summary['name']}")
                st.markdown(f"**{translations['type'][lang_code]}:** {summary['type']}")
                st.markdown(f"**{translations['loc'][lang_code]}:** {summary['lines_of_code']}")
                st.markdown(f"**{translations['complexity'][lang_code]}:** {summary['complexity']}")
            
            with col2:
                st.markdown(f"**{translations['functions'][lang_code]}:** {summary['num_functions']}")
                st.markdown(f"**{translations['classes'][lang_code]}:** {summary['num_classes']}")
                st.markdown(f"**{translations['imports'][lang_code]}:** {summary['num_imports']}")
                st.markdown(f"**{translations['quantum_elements'][lang_code]}:** {summary['quantum_elements']}")
        
        # Display model details
        with st.expander(translations["model_details"][lang_code]):
            # Display functions
            if model_info.get("functions"):
                st.subheader(translations["functions"][lang_code])
                st.write(", ".join(model_info["functions"]))
            
            # Display classes
            if model_info.get("classes"):
                st.subheader(translations["classes"][lang_code])
                st.write(", ".join(model_info["classes"]))
            
            # Display imports
            if model_info.get("imports"):
                st.subheader(translations["imports"][lang_code])
                st.write(", ".join(model_info["imports"]))
            
            # Display quantum elements
            if model_info.get("quantum_elements"):
                st.subheader(translations["quantum_elements"][lang_code])
                st.write(", ".join(model_info["quantum_elements"]))
        
        # Display source code
        with st.expander(translations["source_code"][lang_code]):
            try:
                with open(selected_module_path, 'r') as f:
                    code = f.read()
                st.code(code, language="python")
            except Exception as e:
                st.error(f"Erreur lors de la lecture du code source: {e}")
