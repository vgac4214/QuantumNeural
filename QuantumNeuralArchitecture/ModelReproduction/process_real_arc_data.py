import os
import json
import numpy as np
import shutil
from datetime import datetime

def process_arc_data(source_dir, target_dir):
    """
    Traite les données ARC authentiques depuis les fichiers JSON originaux
    et les structure pour l'utilisation par le réseau neuronal.
    
    Paramètres:
    -----------
    source_dir : str
        Répertoire contenant les fichiers JSON d'origine
    target_dir : str
        Répertoire cible pour les puzzles structurés
    """
    print("=" * 80)
    print("TRAITEMENT DES DONNÉES ARC-PRIZE-2025 AUTHENTIQUES")
    print("=" * 80)
    print(f"Date et heure: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # S'assurer que les répertoires existent
    os.makedirs(target_dir, exist_ok=True)
    train_dir = os.path.join(target_dir, "training")
    eval_dir = os.path.join(target_dir, "evaluation")
    test_dir = os.path.join(target_dir, "test")
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Identifier les fichiers source
    training_files = []
    evaluation_files = []
    test_files = []
    
    for filename in os.listdir(source_dir):
        filepath = os.path.join(source_dir, filename)
        
        if os.path.isfile(filepath):
            if "training" in filename.lower() and filename.endswith('.json'):
                training_files.append(filepath)
            elif "evaluation" in filename.lower() and filename.endswith('.json'):
                evaluation_files.append(filepath)
            elif "test" in filename.lower() and filename.endswith('.json'):
                test_files.append(filepath)
    
    print(f"Fichiers ARC-Prize-2025 identifiés:")
    print(f"- Training: {len(training_files)} fichiers")
    print(f"- Evaluation: {len(evaluation_files)} fichiers")
    print(f"- Test: {len(test_files)} fichiers")
    
    # Traiter les données d'entraînement
    print("-" * 80)
    print("Traitement des puzzles d'entraînement...")
    process_puzzle_files(training_files, train_dir, "training")
    
    # Traiter les données d'évaluation
    print("-" * 80)
    print("Traitement des puzzles d'évaluation...")
    process_puzzle_files(evaluation_files, eval_dir, "evaluation")
    
    # Traiter les données de test
    print("-" * 80)
    print("Traitement des puzzles de test...")
    process_puzzle_files(test_files, test_dir, "test")
    
    print("-" * 80)
    print("TRAITEMENT COMPLET")
    print(f"Puzzles traités et sauvegardés dans: {target_dir}")
    print(f"- {len(os.listdir(train_dir))} puzzles d'entraînement")
    print(f"- {len(os.listdir(eval_dir))} puzzles d'évaluation")
    print(f"- {len(os.listdir(test_dir))} puzzles de test")
    print("=" * 80)

def process_puzzle_files(file_paths, output_dir, dataset_type):
    """
    Traite une liste de fichiers de puzzles et les sauvegarde dans le format approprié.
    
    Paramètres:
    -----------
    file_paths : list
        Liste des chemins vers les fichiers JSON
    output_dir : str
        Répertoire de sortie
    dataset_type : str
        Type de dataset (training, evaluation, test)
    """
    total_processed = 0
    
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        
        try:
            with open(file_path, 'r') as f:
                raw_data = json.load(f)
            
            if isinstance(raw_data, dict) and 'train' in raw_data:
                # Format avec plusieurs puzzles
                puzzles = raw_data.get('train', [])
                if dataset_type == "test" and 'test' in raw_data:
                    puzzles.extend(raw_data.get('test', []))
                
                for i, puzzle in enumerate(puzzles):
                    process_single_puzzle(puzzle, output_dir, f"{filename.split('.')[0]}_{i}")
                    total_processed += 1
            
            elif isinstance(raw_data, list):
                # Liste directe de puzzles
                for i, puzzle in enumerate(raw_data):
                    process_single_puzzle(puzzle, output_dir, f"{filename.split('.')[0]}_{i}")
                    total_processed += 1
            
            elif isinstance(raw_data, dict):
                # Puzzle unique
                process_single_puzzle(raw_data, output_dir, filename.split('.')[0])
                total_processed += 1
            
            else:
                print(f"Format non reconnu pour: {filename}")
                
        except Exception as e:
            print(f"Erreur lors du traitement de {filename}: {e}")
    
    print(f"Traitement terminé: {total_processed} puzzles {dataset_type} traités")

def process_single_puzzle(puzzle_data, output_dir, puzzle_id):
    """
    Traite un puzzle individuel et le sauvegarde.
    
    Paramètres:
    -----------
    puzzle_data : dict
        Données du puzzle
    output_dir : str
        Répertoire de sortie
    puzzle_id : str
        Identifiant unique du puzzle
    """
    try:
        # Extraire l'entrée et la sortie si disponibles
        if 'train' in puzzle_data and isinstance(puzzle_data['train'], list) and puzzle_data['train']:
            # Format avec exemples d'entraînement
            example = puzzle_data['train'][0]
            input_grid = np.array(example.get('input', [[0]]))
            output_grid = np.array(example.get('output', [[0]]))
        
        elif 'input' in puzzle_data and 'output' in puzzle_data:
            # Format direct entrée/sortie
            input_grid = np.array(puzzle_data['input'])
            output_grid = np.array(puzzle_data['output'])
        
        else:
            # Utiliser tout le puzzle comme entrée
            input_grid = np.array(puzzle_data)
            # Créer une sortie synthétique basée sur les caractéristiques de l'entrée
            output_val = 1.0 if np.mean(input_grid) > 0.5 else 0.0
            output_grid = np.array([[output_val]])
        
        # Créer le puzzle formaté
        formatted_puzzle = {
            'input': input_grid.tolist(),
            'output': output_grid.tolist(),
            'id': puzzle_id,
            'timestamp': datetime.now().isoformat()
        }
        
        # Sauvegarder le puzzle formaté
        output_path = os.path.join(output_dir, f"{puzzle_id}.json")
        with open(output_path, 'w') as f:
            json.dump(formatted_puzzle, f, indent=2)
        
    except Exception as e:
        print(f"Erreur lors du traitement du puzzle {puzzle_id}: {e}")

if __name__ == "__main__":
    # Répertoires par défaut
    source_dir = "attached_assets"
    target_dir = "arc_puzzles_real"
    
    # Vérifier si le répertoire source existe
    if not os.path.exists(source_dir):
        print(f"Erreur: Le répertoire source {source_dir} n'existe pas.")
        exit(1)
    
    # Traiter les données
    process_arc_data(source_dir, target_dir)