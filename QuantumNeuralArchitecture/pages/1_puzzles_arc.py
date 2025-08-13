import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add utils directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import utility modules
from utils.data_loader import list_available_puzzles, load_puzzle
from utils.visualization import visualize_puzzle

# Set page config
st.set_page_config(
    page_title="Puzzles ARC",
    page_icon="🧩",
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
        "fr": "Visualisation des Puzzles ARC",
        "en": "ARC Puzzle Visualization"
    },
    "description": {
        "fr": """
        Cette page vous permet de visualiser les puzzles ARC (Abstraction and Reasoning Corpus).
        Sélectionnez un ensemble de données et un puzzle pour le visualiser.
        """,
        "en": """
        This page allows you to visualize ARC (Abstraction and Reasoning Corpus) puzzles.
        Select a dataset and a puzzle to visualize it.
        """
    },
    "dataset": {
        "fr": "Ensemble de données",
        "en": "Dataset"
    },
    "training": {
        "fr": "Entraînement",
        "en": "Training"
    },
    "evaluation": {
        "fr": "Évaluation",
        "en": "Evaluation"
    },
    "test": {
        "fr": "Test",
        "en": "Test"
    },
    "puzzle": {
        "fr": "Puzzle",
        "en": "Puzzle"
    },
    "input": {
        "fr": "Entrée",
        "en": "Input"
    },
    "output": {
        "fr": "Sortie",
        "en": "Output"
    },
    "no_puzzle": {
        "fr": "Aucun puzzle sélectionné",
        "en": "No puzzle selected"
    },
    "puzzle_info": {
        "fr": "Informations sur le puzzle",
        "en": "Puzzle Information"
    },
    "no_dataset": {
        "fr": "Le répertoire de l'ensemble de données n'existe pas",
        "en": "Dataset directory does not exist"
    },
    "input_grid": {
        "fr": "Grille d'entrée",
        "en": "Input Grid"
    },
    "output_grid": {
        "fr": "Grille de sortie",
        "en": "Output Grid"
    },
    "train_pairs": {
        "fr": "Paires d'entraînement",
        "en": "Training Pairs"
    },
    "test_pairs": {
        "fr": "Paires de test",
        "en": "Test Pairs"
    },
    "pair": {
        "fr": "Paire",
        "en": "Pair"
    }
}

# Main page content
st.title(translations["title"][lang_code])
st.markdown(translations["description"][lang_code])

# Dataset selection
dataset_options = {
    translations["training"][lang_code]: "arc_puzzles_real/training",
    translations["evaluation"][lang_code]: "arc_puzzles_real/evaluation",
    translations["test"][lang_code]: "arc_puzzles_real/test"
}

selected_dataset = st.selectbox(
    translations["dataset"][lang_code],
    list(dataset_options.keys())
)

dataset_path = dataset_options[selected_dataset]

# Check if dataset directory exists
if not os.path.exists(dataset_path):
    st.warning(f"{translations['no_dataset'][lang_code]}: {dataset_path}")
else:
    # List puzzles in the dataset
    puzzle_files = list_available_puzzles(dataset_path)
    
    if not puzzle_files:
        st.warning(f"{translations['no_puzzle'][lang_code]}")
    else:
        # Puzzle selection
        selected_puzzle = st.selectbox(
            translations["puzzle"][lang_code],
            puzzle_files
        )
        
        # Load selected puzzle
        puzzle_path = os.path.join(dataset_path, selected_puzzle)
        puzzle_data = load_puzzle(puzzle_path)
        
        if puzzle_data:
            # Display puzzle information
            st.header(translations["puzzle_info"][lang_code])
            
            # Extract training pairs
            train_pairs = puzzle_data.get("train", [])
            
            # Extract test pairs
            test_pairs = puzzle_data.get("test", [])
            
            # Display training pairs
            st.subheader(translations["train_pairs"][lang_code])
            
            for i, pair in enumerate(train_pairs):
                st.markdown(f"**{translations['pair'][lang_code]} {i+1}**")
                
                # Create columns for input and output
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**{translations['input'][lang_code]}**")
                    input_grid = np.array(pair["input"])
                    fig = visualize_puzzle(input_grid, f"{translations['input_grid'][lang_code]} {i+1}")
                    st.pyplot(fig)
                
                with col2:
                    st.markdown(f"**{translations['output'][lang_code]}**")
                    output_grid = np.array(pair["output"])
                    fig = visualize_puzzle(output_grid, f"{translations['output_grid'][lang_code]} {i+1}")
                    st.pyplot(fig)
            
            # Display test pairs
            if test_pairs:
                st.subheader(translations["test_pairs"][lang_code])
                
                for i, pair in enumerate(test_pairs):
                    st.markdown(f"**{translations['pair'][lang_code]} {i+1}**")
                    
                    # Create columns for input and output
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(f"**{translations['input'][lang_code]}**")
                        input_grid = np.array(pair["input"])
                        fig = visualize_puzzle(input_grid, f"{translations['input_grid'][lang_code]} {i+1}")
                        st.pyplot(fig)
                    
                    with col2:
                        st.markdown(f"**{translations['output'][lang_code]}**")
                        # Test pairs may not have outputs
                        if "output" in pair:
                            output_grid = np.array(pair["output"])
                            fig = visualize_puzzle(output_grid, f"{translations['output_grid'][lang_code]} {i+1}")
                            st.pyplot(fig)
                        else:
                            st.write("?")
