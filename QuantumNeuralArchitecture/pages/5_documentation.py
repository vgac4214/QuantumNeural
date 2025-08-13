import streamlit as st
import os
import sys

# Set page config
st.set_page_config(
    page_title="Documentation",
    page_icon="📚",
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
        "fr": "Documentation",
        "en": "Documentation"
    },
    "introduction": {
        "fr": "Introduction",
        "en": "Introduction"
    },
    "introduction_text": {
        "fr": """
        Bienvenue dans la documentation de l'application d'analyse des modèles de réseaux neuronaux quantiques 
        pour la résolution des puzzles ARC (Abstraction and Reasoning Corpus).
        
        Cette application vous permet de visualiser et d'analyser les modèles de réseaux neuronaux quantiques 
        utilisés pour résoudre les puzzles ARC. Vous pouvez explorer les différentes pages pour visualiser 
        les puzzles, examiner l'architecture des modèles, analyser les résultats d'entraînement et comparer 
        les métriques de performance.
        """,
        "en": """
        Welcome to the documentation of the quantum neural network model analysis application 
        for solving ARC (Abstraction and Reasoning Corpus) puzzles.
        
        This application allows you to visualize and analyze the quantum neural network models 
        used to solve ARC puzzles. You can explore the different pages to visualize puzzles, 
        examine model architecture, analyze training results, and compare performance metrics.
        """
    },
    "pages": {
        "fr": "Pages de l'Application",
        "en": "Application Pages"
    },
    "home_page": {
        "fr": "Page d'Accueil",
        "en": "Home Page"
    },
    "home_page_text": {
        "fr": """
        La page d'accueil fournit une vue d'ensemble du projet, y compris:
        
        - Une introduction au projet
        - Les composants principaux du réseau neuronal
        - Un aperçu des ensembles de puzzles ARC
        - Des métriques de performance globales
        - Une visualisation simplifiée de l'architecture du modèle
        """,
        "en": """
        The home page provides an overview of the project, including:
        
        - An introduction to the project
        - The main components of the neural network
        - An overview of the ARC puzzle sets
        - Global performance metrics
        - A simplified visualization of the model architecture
        """
    },
    "puzzles_page": {
        "fr": "Page des Puzzles ARC",
        "en": "ARC Puzzles Page"
    },
    "puzzles_page_text": {
        "fr": """
        La page des puzzles ARC vous permet de visualiser les puzzles ARC, y compris:
        
        - Sélection de l'ensemble de données (entraînement, évaluation, test)
        - Sélection du puzzle
        - Visualisation des paires d'entraînement (entrée et sortie)
        - Visualisation des paires de test (entrée et sortie si disponible)
        """,
        "en": """
        The ARC puzzles page allows you to visualize ARC puzzles, including:
        
        - Dataset selection (training, evaluation, test)
        - Puzzle selection
        - Training pair visualization (input and output)
        - Test pair visualization (input and output if available)
        """
    },
    "models_page": {
        "fr": "Page des Modèles Neuronaux",
        "en": "Neural Models Page"
    },
    "models_page_text": {
        "fr": """
        La page des modèles neuronaux vous permet d'analyser l'architecture des modèles, y compris:
        
        - Sélection du module à analyser
        - Visualisation de l'architecture du modèle
        - Résumé du modèle (nom, type, lignes de code, complexité, etc.)
        - Détails du modèle (fonctions, classes, imports, éléments quantiques)
        - Visualisation du code source
        """,
        "en": """
        The neural models page allows you to analyze model architecture, including:
        
        - Module selection for analysis
        - Model architecture visualization
        - Model summary (name, type, lines of code, complexity, etc.)
        - Model details (functions, classes, imports, quantum elements)
        - Source code visualization
        """
    },
    "results_page": {
        "fr": "Page des Résultats d'Entraînement",
        "en": "Training Results Page"
    },
    "results_page_text": {
        "fr": """
        La page des résultats d'entraînement affiche les métriques et les journaux d'entraînement, y compris:
        
        - Métriques d'entraînement (précision, auto-organisation, généralisation, complexité)
        - Visualisation de la progression de l'entraînement
        - Table des journaux d'entraînement
        """,
        "en": """
        The training results page displays training metrics and logs, including:
        
        - Training metrics (accuracy, self-organization, generalization, complexity)
        - Training progress visualization
        - Training logs table
        """
    },
    "comparison_page": {
        "fr": "Page de Comparaison des Métriques",
        "en": "Metrics Comparison Page"
    },
    "comparison_page_text": {
        "fr": """
        La page de comparaison des métriques permet de comparer les performances du modèle, y compris:
        
        - Sélection du module à évaluer
        - Affichage des métriques de référence
        - Affichage des métriques actuelles
        - Visualisation comparative des métriques
        - Table de comparaison détaillée
        - Rapport de performance complet
        """,
        "en": """
        The metrics comparison page allows you to compare model performance, including:
        
        - Module selection for evaluation
        - Display of reference metrics
        - Display of actual metrics
        - Comparative visualization of metrics
        - Detailed comparison table
        - Complete performance report
        """
    },
    "arc_puzzles": {
        "fr": "Puzzles ARC",
        "en": "ARC Puzzles"
    },
    "arc_puzzles_text": {
        "fr": """
        Les puzzles ARC (Abstraction and Reasoning Corpus) sont un ensemble de tâches de raisonnement visuel 
        conçus pour tester la capacité des systèmes d'intelligence artificielle à comprendre et à appliquer 
        des concepts abstraits.
        
        Chaque puzzle ARC consiste en une paire d'entrée-sortie où l'objectif est de découvrir la règle 
        qui transforme l'entrée en sortie, puis d'appliquer cette règle à de nouvelles entrées.
        
        Structure d'un puzzle ARC:
        - Plusieurs paires d'entraînement (entrée, sortie)
        - Une ou plusieurs paires de test (entrée, sortie à prédire)
        
        Les puzzles sont stockés au format JSON avec la structure suivante:
        ```json
        {
          "train": [
            {
              "input": [[0, 0, 0], [1, 1, 1], [0, 0, 0]],
              "output": [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
            },
            ...
          ],
          "test": [
            {
              "input": [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
              "output": [[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]]
            },
            ...
          ]
        }
        ```
        """,
        "en": """
        ARC (Abstraction and Reasoning Corpus) puzzles are a set of visual reasoning tasks 
        designed to test the ability of artificial intelligence systems to understand and apply 
        abstract concepts.
        
        Each ARC puzzle consists of an input-output pair where the goal is to discover the rule 
        that transforms the input into the output, then apply this rule to new inputs.
        
        ARC puzzle structure:
        - Multiple training pairs (input, output)
        - One or more test pairs (input, output to predict)
        
        The puzzles are stored in JSON format with the following structure:
        ```json
        {
          "train": [
            {
              "input": [[0, 0, 0], [1, 1, 1], [0, 0, 0]],
              "output": [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
            },
            ...
          ],
          "test": [
            {
              "input": [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
              "output": [[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]]
            },
            ...
          ]
        }
        ```
        """
    },
    "quantum_nn": {
        "fr": "Réseaux Neuronaux Quantiques",
        "en": "Quantum Neural Networks"
    },
    "quantum_nn_text": {
        "fr": """
        Les réseaux neuronaux quantiques (QNN) sont une extension des réseaux neuronaux classiques 
        qui utilisent les principes de la mécanique quantique pour améliorer les capacités d'apprentissage.
        
        Caractéristiques des réseaux neuronaux quantiques:
        
        - **Encodage quantique**: Conversion des données classiques en états quantiques
        - **Traitement quantique**: Utilisation de portes quantiques pour le traitement
        - **Mesure quantique**: Conversion des états quantiques en résultats classiques
        - **Superposition**: Un qubit peut exister dans plusieurs états simultanément
        - **Intrication**: Les qubits peuvent être corrélés de manière non classique
        - **Interférence**: Les amplitudes quantiques peuvent interférer constructivement ou destructivement
        
        Avantages des réseaux neuronaux quantiques:
        
        - Exploration parallèle de l'espace des solutions
        - Potentiel de traitement exponentiel par rapport aux bits classiques
        - Capacité à capturer des corrélations complexes dans les données
        
        Composants du réseau neuronal quantique:
        
        1. **advanced_quantum_neural_network.py**: Implémentation avancée du réseau neuronal quantique
        2. **quantum_gravity_simulator.py**: Simulateur de gravité quantique pour l'optimisation du réseau
        3. **evolved_quantum_neural_network.py**: Version évoluée du réseau neuronal quantique
        4. **neural_network_integration.py**: Intégration des différents composants du réseau
        5. **process_real_arc_data.py**: Traitement des données ARC réelles
        """,
        "en": """
        Quantum Neural Networks (QNN) are an extension of classical neural networks 
        that use quantum mechanics principles to enhance learning capabilities.
        
        Characteristics of quantum neural networks:
        
        - **Quantum Encoding**: Converting classical data into quantum states
        - **Quantum Processing**: Using quantum gates for processing
        - **Quantum Measurement**: Converting quantum states into classical results
        - **Superposition**: A qubit can exist in multiple states simultaneously
        - **Entanglement**: Qubits can be correlated in a non-classical way
        - **Interference**: Quantum amplitudes can interfere constructively or destructively
        
        Advantages of quantum neural networks:
        
        - Parallel exploration of the solution space
        - Potential for exponential processing compared to classical bits
        - Ability to capture complex correlations in data
        
        Quantum neural network components:
        
        1. **advanced_quantum_neural_network.py**: Advanced implementation of quantum neural network
        2. **quantum_gravity_simulator.py**: Quantum gravity simulator for network optimization
        3. **evolved_quantum_neural_network.py**: Evolved version of quantum neural network
        4. **neural_network_integration.py**: Integration of different network components
        5. **process_real_arc_data.py**: Processing of real ARC data
        """
    },
    "performance_metrics": {
        "fr": "Métriques de Performance",
        "en": "Performance Metrics"
    },
    "performance_metrics_text": {
        "fr": """
        Les métriques de performance suivantes sont utilisées pour évaluer les modèles:
        
        - **Précision (Accuracy)**: Pourcentage de puzzles correctement résolus
        - **Auto-organisation**: Capacité du modèle à s'organiser en structures cohérentes
        - **Généralisation**: Capacité du modèle à appliquer les connaissances à de nouvelles situations
        - **Complexité**: Mesure de la complexité du modèle (nombre de paramètres, opérations, etc.)
        
        Les métriques de référence pour ce projet sont:
        - Précision: 92.58%
        - Auto-organisation: 87.3%
        - Généralisation: 83.9%
        - Complexité: 68.5
        """,
        "en": """
        The following performance metrics are used to evaluate the models:
        
        - **Accuracy**: Percentage of puzzles correctly solved
        - **Self-organization**: Model's ability to organize into coherent structures
        - **Generalization**: Model's ability to apply knowledge to new situations
        - **Complexity**: Measure of model complexity (number of parameters, operations, etc.)
        
        Reference metrics for this project are:
        - Accuracy: 92.58%
        - Self-organization: 87.3%
        - Generalization: 83.9%
        - Complexity: 68.5
        """
    }
}

# Main page content
st.title(translations["title"][lang_code])

# Introduction
st.header(translations["introduction"][lang_code])
st.markdown(translations["introduction_text"][lang_code])

# Application pages
st.header(translations["pages"][lang_code])

with st.expander(translations["home_page"][lang_code]):
    st.markdown(translations["home_page_text"][lang_code])

with st.expander(translations["puzzles_page"][lang_code]):
    st.markdown(translations["puzzles_page_text"][lang_code])

with st.expander(translations["models_page"][lang_code]):
    st.markdown(translations["models_page_text"][lang_code])

with st.expander(translations["results_page"][lang_code]):
    st.markdown(translations["results_page_text"][lang_code])

with st.expander(translations["comparison_page"][lang_code]):
    st.markdown(translations["comparison_page_text"][lang_code])

# Technical documentation
st.header(translations["arc_puzzles"][lang_code])
st.markdown(translations["arc_puzzles_text"][lang_code])

st.header(translations["quantum_nn"][lang_code])
st.markdown(translations["quantum_nn_text"][lang_code])

st.header(translations["performance_metrics"][lang_code])
st.markdown(translations["performance_metrics_text"][lang_code])
