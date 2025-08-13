import os
import json
import numpy as np
import pandas as pd
import streamlit as st

def list_available_puzzles(directory):
    """
    List all available ARC puzzles in a given directory.
    
    Args:
        directory: Path to the directory containing puzzle files
        
    Returns:
        List of puzzle filenames
    """
    if not os.path.exists(directory):
        return []
    
    puzzle_files = []
    for file in os.listdir(directory):
        if file.endswith('.json'):
            puzzle_files.append(file)
    
    return puzzle_files

def load_puzzle(file_path):
    """
    Load an ARC puzzle from a JSON file.
    
    Args:
        file_path: Path to the puzzle JSON file
        
    Returns:
        Dictionary containing the puzzle data
    """
    try:
        with open(file_path, 'r') as f:
            puzzle_data = json.load(f)
        return puzzle_data
    except Exception as e:
        st.error(f"Erreur lors du chargement du puzzle: {e}")
        return None

def load_training_results(file_path="resultats_entrainement_complet.md"):
    """
    Load training results from the markdown file.
    
    Args:
        file_path: Path to the training results markdown file
        
    Returns:
        Dictionary containing training metrics and results
    """
    try:
        results = {}
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                content = f.read()
                
            # Parse the markdown content to extract metrics
            # This is a simplified placeholder parser
            lines = content.split('\n')
            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower().replace(' ', '_')
                    value = value.strip()
                    # Try to convert to number if possible
                    try:
                        value = float(value.replace('%', ''))
                    except ValueError:
                        pass
                    
                    results[key] = value
                    
        return results
    except Exception as e:
        st.error(f"Erreur lors du chargement des résultats d'entraînement: {e}")
        return {}

def load_training_logs(file_path="logs_entrainement_authentique.txt"):
    """
    Load training logs from the text file.
    
    Args:
        file_path: Path to the training logs text file
        
    Returns:
        List of log entries
    """
    try:
        logs = []
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                logs = f.readlines()
                
        # Process logs to extract epoch, loss, accuracy, etc.
        processed_logs = []
        for log in logs:
            # Parse log line to extract metrics
            entry = {}
            log = log.strip()
            
            if 'Epoch' in log:
                parts = log.split()
                for i, part in enumerate(parts):
                    if part == 'Epoch':
                        try:
                            entry['epoch'] = int(parts[i+1].rstrip(':,'))
                        except (IndexError, ValueError):
                            pass
                    elif part == 'loss:':
                        try:
                            entry['loss'] = float(parts[i+1].rstrip(','))
                        except (IndexError, ValueError):
                            pass
                    elif part == 'accuracy:':
                        try:
                            entry['accuracy'] = float(parts[i+1].rstrip(','))
                        except (IndexError, ValueError):
                            pass
                
                if entry:
                    processed_logs.append(entry)
                
        return processed_logs
    except Exception as e:
        st.error(f"Erreur lors du chargement des logs d'entraînement: {e}")
        return []

def load_neural_network_modules():
    """
    Check for the existence of neural network modules and return their paths.
    
    Returns:
        Dictionary with module names and their paths
    """
    modules = {
        "advanced_quantum_neural_network": "advanced_quantum_neural_network.py",
        "quantum_gravity_simulator": "quantum_gravity_simulator.py",
        "evolved_quantum_neural_network": "evolved_quantum_neural_network.py",
        "neural_network_integration": "neural_network_integration.py",
        "process_real_arc_data": "process_real_arc_data.py"
    }
    
    existing_modules = {}
    for name, path in modules.items():
        if os.path.exists(path):
            existing_modules[name] = path
    
    return existing_modules
