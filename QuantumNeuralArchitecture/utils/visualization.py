import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import ListedColormap
import io

# Define a colormap for ARC puzzles
ARC_COLORS = np.array([
    [0, 0, 0],       # 0: Black
    [0, 0, 255],     # 1: Blue 
    [255, 0, 0],     # 2: Red
    [0, 255, 0],     # 3: Green
    [255, 255, 0],   # 4: Yellow
    [255, 0, 255],   # 5: Magenta
    [0, 255, 255],   # 6: Cyan
    [255, 128, 0],   # 7: Orange
    [128, 0, 255],   # 8: Purple
    [0, 128, 255],   # 9: Light blue
]) / 255.0

ARC_CMAP = ListedColormap(ARC_COLORS)

def visualize_puzzle(grid, title=None):
    """
    Visualize an ARC puzzle grid.
    
    Args:
        grid: 2D numpy array representing the puzzle grid
        title: Optional title for the visualization
        
    Returns:
        Matplotlib figure object
    """
    if grid is None:
        return None
    
    # Convert to numpy array if it's not already
    if not isinstance(grid, np.ndarray):
        try:
            grid = np.array(grid)
        except:
            st.error("Le format de la grille n'est pas valide")
            return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(5, 5))
    
    # Display the grid with the ARC color map
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9)
    
    # Add grid lines
    ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=2)
    
    # Set title if provided
    if title:
        ax.set_title(title)
    
    # Remove axis ticks
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add coordinates as text
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            color = 'white' if grid[i, j] in [0, 1, 5, 8] else 'black'
            ax.text(j, i, str(grid[i, j]), ha='center', va='center', color=color)
    
    plt.tight_layout()
    return fig

def visualize_model_architecture(model_structure=None):
    """
    Visualize the architecture of a neural network model.
    
    Args:
        model_structure: Dictionary describing the model structure
        
    Returns:
        Matplotlib figure object
    """
    # If no model structure is provided, create a default structure
    if model_structure is None:
        model_structure = {
            "layers": [
                {"name": "Input", "nodes": 10, "type": "input"},
                {"name": "Quantum Encoding", "nodes": 8, "type": "quantum"},
                {"name": "Quantum Processing", "nodes": 12, "type": "quantum"},
                {"name": "Classical Processing", "nodes": 6, "type": "classical"},
                {"name": "Output", "nodes": 4, "type": "output"}
            ],
            "connections": [
                (0, 1), (1, 2), (2, 3), (3, 4)
            ]
        }
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Define colors for different layer types
    layer_colors = {
        "input": "lightblue",
        "quantum": "lightgreen",
        "classical": "lightsalmon",
        "output": "plum"
    }
    
    # Draw layers
    layer_positions = {}
    max_nodes = max(layer["nodes"] for layer in model_structure["layers"])
    
    for i, layer in enumerate(model_structure["layers"]):
        x = i
        layer_positions[i] = []
        
        for j in range(layer["nodes"]):
            y = (max_nodes - layer["nodes"]) / 2 + j
            layer_positions[i].append((x, y))
            
            circle = plt.Circle((x, y), 0.2, 
                               color=layer_colors.get(layer["type"], "gray"),
                               alpha=0.8)
            ax.add_patch(circle)
        
        # Add layer name
        ax.text(x, -0.5, layer["name"], ha='center', va='center')
    
    # Draw connections
    for start, end in model_structure["connections"]:
        for start_pos in layer_positions[start]:
            for end_pos in layer_positions[end]:
                ax.plot([start_pos[0], end_pos[0]], 
                       [start_pos[1], end_pos[1]], 
                       'k-', alpha=0.1)
    
    # Set axis limits
    ax.set_xlim(-0.5, len(model_structure["layers"]) - 0.5)
    ax.set_ylim(-1, max_nodes)
    
    # Remove axis ticks
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Set title
    ax.set_title("Architecture du Réseau Neuronal Quantique")
    
    plt.tight_layout()
    return fig

def visualize_training_progress(logs):
    """
    Visualize the training progress based on logs.
    
    Args:
        logs: List of dictionaries containing training metrics
        
    Returns:
        Matplotlib figure object
    """
    if not logs:
        return None
    
    epochs = [log.get('epoch', i) for i, log in enumerate(logs)]
    
    # Check if we have loss and accuracy metrics
    has_loss = all('loss' in log for log in logs)
    has_accuracy = all('accuracy' in log for log in logs)
    
    if not has_loss and not has_accuracy:
        return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot loss
    if has_loss:
        losses = [log.get('loss', 0) for log in logs]
        ax.plot(epochs, losses, 'b-', label='Loss')
    
    # Create second y-axis for accuracy
    if has_accuracy:
        ax2 = ax.twinx()
        accuracies = [log.get('accuracy', 0) for log in logs]
        ax2.plot(epochs, accuracies, 'r-', label='Accuracy')
        ax2.set_ylabel('Accuracy', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2.set_ylim(0, 1)
    
    # Set labels and title
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss', color='b')
    ax.tick_params(axis='y', labelcolor='b')
    ax.set_title('Évolution de l\'entraînement')
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add legend
    lines_1, labels_1 = ax.get_legend_handles_labels()
    if has_accuracy:
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center')
    else:
        ax.legend(loc='upper right')
    
    plt.tight_layout()
    return fig

def visualize_metrics_comparison(actual_metrics, reference_metrics):
    """
    Visualize a comparison between actual and reference metrics.
    
    Args:
        actual_metrics: Dictionary of actual metrics
        reference_metrics: Dictionary of reference metrics
        
    Returns:
        Matplotlib figure object
    """
    if not actual_metrics or not reference_metrics:
        return None
    
    # Identify common metrics
    common_metrics = set(actual_metrics.keys()) & set(reference_metrics.keys())
    if not common_metrics:
        return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Set positions for bars
    metric_names = list(common_metrics)
    x = np.arange(len(metric_names))
    width = 0.35
    
    # Extract metric values
    actual_values = [actual_metrics.get(m, 0) for m in metric_names]
    reference_values = [reference_metrics.get(m, 0) for m in metric_names]
    
    # Plot bars
    ax.bar(x - width/2, actual_values, width, label='Actuel')
    ax.bar(x + width/2, reference_values, width, label='Référence')
    
    # Add labels and title
    ax.set_xlabel('Métrique')
    ax.set_ylabel('Valeur')
    ax.set_title('Comparaison des métriques')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    
    # Add legend
    ax.legend()
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')
    
    # Rotate x-axis labels if needed
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    return fig
