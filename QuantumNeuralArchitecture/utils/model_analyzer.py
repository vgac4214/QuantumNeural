import os
import re
import ast
import importlib.util
import streamlit as st
import numpy as np
import pandas as pd

def analyze_model(module_path):
    """
    Analyze a neural network model module to extract its structure.
    
    Args:
        module_path: Path to the Python module file
        
    Returns:
        Dictionary containing model structure information
    """
    if not os.path.exists(module_path):
        st.error(f"Le module {module_path} n'existe pas.")
        return None
    
    try:
        # Read the module content
        with open(module_path, 'r') as f:
            content = f.read()
        
        # Extract structure information
        model_info = {
            "file_path": module_path,
            "name": os.path.basename(module_path),
            "size": os.path.getsize(module_path),
            "layers": [],
            "functions": [],
            "classes": [],
            "imports": []
        }
        
        # Parse imports
        import_pattern = r'^import\s+([^\s]+)|^from\s+([^\s]+)\s+import'
        for match in re.finditer(import_pattern, content, re.MULTILINE):
            if match.group(1):
                model_info["imports"].append(match.group(1))
            elif match.group(2):
                model_info["imports"].append(match.group(2))
        
        # Parse functions
        function_pattern = r'def\s+([^\s\(]+)'
        for match in re.finditer(function_pattern, content, re.MULTILINE):
            model_info["functions"].append(match.group(1))
        
        # Parse classes
        class_pattern = r'class\s+([^\s\(]+)'
        for match in re.finditer(class_pattern, content, re.MULTILINE):
            model_info["classes"].append(match.group(1))
        
        # Try to extract layer information
        layer_patterns = [
            r'Layer\(.*?units=(\d+)',
            r'nn\.Linear\(.*?(\d+)',
            r'Dense\(.*?units=(\d+)'
        ]
        
        for pattern in layer_patterns:
            for match in re.finditer(pattern, content):
                try:
                    nodes = int(match.group(1))
                    model_info["layers"].append({
                        "nodes": nodes,
                        "type": "unknown"
                    })
                except (ValueError, IndexError):
                    pass
        
        # Special handling for quantum-specific patterns
        quantum_patterns = [
            r'qml\.qnode',
            r'QuantumCircuit',
            r'qiskit',
            r'cirq',
            r'PauliX|PauliY|PauliZ',
            r'Hadamard',
            r'CNOT'
        ]
        
        model_info["quantum_elements"] = []
        for pattern in quantum_patterns:
            for match in re.finditer(pattern, content):
                model_info["quantum_elements"].append(match.group(0))
        
        # Count lines of code
        model_info["loc"] = len(content.split('\n'))
        
        # Estimate complexity
        # This is a very simplified approach - just counting conditional statements and loops
        complexity_patterns = [r'\sif\s', r'\sfor\s', r'\swhile\s', r'\selif\s', r'\selse\s']
        complexity_count = 0
        for pattern in complexity_patterns:
            complexity_count += len(re.findall(pattern, content))
        
        model_info["complexity"] = complexity_count
        
        return model_info
        
    except Exception as e:
        st.error(f"Erreur lors de l'analyse du module: {e}")
        return None

def extract_model_architecture(module_path):
    """
    Extract the neural network architecture from a module.
    
    Args:
        module_path: Path to the Python module file
        
    Returns:
        Dictionary representing the model architecture
    """
    model_info = analyze_model(module_path)
    if not model_info:
        return None
    
    # Build a simplified representation of the architecture
    architecture = {
        "layers": [],
        "connections": []
    }
    
    # Add input layer
    architecture["layers"].append({
        "name": "Input",
        "nodes": 10,  # Default value
        "type": "input"
    })
    
    # Process extracted layers
    extracted_layers = model_info.get("layers", [])
    
    # If we have quantum elements, include quantum processing layers
    if model_info.get("quantum_elements"):
        architecture["layers"].append({
            "name": "Quantum Encoding",
            "nodes": 8,  # Default value
            "type": "quantum"
        })
        
        architecture["layers"].append({
            "name": "Quantum Processing",
            "nodes": 12,  # Default value
            "type": "quantum"
        })
    
    # Add classical processing layers based on extracted information
    if extracted_layers:
        for i, layer in enumerate(extracted_layers):
            architecture["layers"].append({
                "name": f"Layer {i+1}",
                "nodes": layer.get("nodes", 6),
                "type": "classical"
            })
    else:
        # Default classical layer if none found
        architecture["layers"].append({
            "name": "Classical Processing",
            "nodes": 6,
            "type": "classical"
        })
    
    # Add output layer
    architecture["layers"].append({
        "name": "Output",
        "nodes": 4,  # Default value
        "type": "output"
    })
    
    # Create connections between consecutive layers
    for i in range(len(architecture["layers"]) - 1):
        architecture["connections"].append((i, i+1))
    
    return architecture

def get_model_summary(module_path):
    """
    Generate a summary of the model.
    
    Args:
        module_path: Path to the Python module file
        
    Returns:
        Dictionary with summary statistics
    """
    model_info = analyze_model(module_path)
    if not model_info:
        return None
    
    # Create summary
    summary = {
        "name": model_info.get("name", "Unknown"),
        "type": "Quantum Neural Network" if model_info.get("quantum_elements") else "Classical Neural Network",
        "lines_of_code": model_info.get("loc", 0),
        "complexity": model_info.get("complexity", 0),
        "num_functions": len(model_info.get("functions", [])),
        "num_classes": len(model_info.get("classes", [])),
        "num_imports": len(model_info.get("imports", [])),
        "quantum_elements": len(model_info.get("quantum_elements", []))
    }
    
    return summary
