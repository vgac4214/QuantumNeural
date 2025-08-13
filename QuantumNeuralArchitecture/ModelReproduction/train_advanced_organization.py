import os
import sys
import time
import json
import numpy as np
from datetime import datetime
from advanced_quantum_neural_network import AdvancedQuantumNeuralNetwork

def main():
    """
    Script principal pour l'entraînement du réseau avancé intégrant les trois mécanismes
    d'auto-organisation simultanément (multi-échelle, méta, et guidée).
    """
    print("=" * 80)
    print("ENTRAÎNEMENT AVANCÉ AVEC INTÉGRATION COMPLÈTE DES MÉCANISMES D'AUTO-ORGANISATION")
    print("=" * 80)
    print(f"Date et heure: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 80)
    
    # Configuration du dossier des puzzles ARC réels
    arc_dir = "arc_puzzles_real"  # Dossier contenant les puzzles ARC authentiques
    
    # Vérification de l'existence des puzzles
    if not os.path.exists(arc_dir):
        print(f"ERREUR: Le dossier des puzzles ARC-Prize-2025 {arc_dir} n'existe pas.")
        print("Veuillez d'abord exécuter process_real_arc_data.py")
        return
    
    # Comptage des puzzles disponibles
    train_dir = os.path.join(arc_dir, "training")
    eval_dir = os.path.join(arc_dir, "evaluation")
    test_dir = os.path.join(arc_dir, "test")
    
    n_train = len([f for f in os.listdir(train_dir) if f.endswith('.json')])
    n_eval = len([f for f in os.listdir(eval_dir) if f.endswith('.json')])
    n_test = len([f for f in os.listdir(test_dir) if f.endswith('.json')])
    
    print(f"Puzzles ARC-Prize-2025 authentiques disponibles:")
    print(f"- Entraînement: {n_train} puzzles")
    print(f"- Évaluation: {n_eval} puzzles")
    print(f"- Test: {n_test} puzzles")
    
    # Configuration avancée du réseau
    print("-" * 80)
    print("CONFIGURATION DU RÉSEAU NEURONAL AVANCÉ")
    
    # Paramètres optimisés
    grid_size = 50
    quantum_layers = [128, 96, 64, 32]
    learning_rate = 0.0007
    
    # Activation de toutes les optimisations
    attention_mechanism = True
    adaptive_activation = True
    multi_scale = True
    meta_organization = True
    guided_organization = True
    
    print("Configurations activées:")
    print(f"- Attention quantique: {attention_mechanism}")
    print(f"- Activations adaptatives: {adaptive_activation}")
    print(f"- Auto-organisation multi-échelle: {multi_scale}")
    print(f"- Méta-auto-organisation: {meta_organization}")
    print(f"- Auto-organisation guidée: {guided_organization}")
    
    # Création du réseau avancé avec intégration complète
    network = AdvancedQuantumNeuralNetwork(
        grid_size=grid_size,
        quantum_layers=quantum_layers,
        learning_rate=learning_rate,
        attention_mechanism=attention_mechanism,
        adaptive_activation=adaptive_activation,
        multi_scale=multi_scale,
        meta_organization=meta_organization,
        guided_organization=guided_organization
    )
    
    # Entraînement complet
    print("-" * 80)
    print("DÉMARRAGE DE L'ENTRAÎNEMENT COMPLET AVEC AUTO-ORGANISATION INTÉGRÉE")
    start_time = time.time()
    
    # Entraînement sur les puzzles ARC authentiques
    results = network.train_on_arc_puzzles(arc_dir, epochs=15, batch_size=32)
    
    # Calcul du temps d'entraînement
    end_time = time.time()
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print(f"Entraînement terminé en {int(hours)}h {int(minutes)}m {int(seconds)}s")
    
    # Création du dossier de résultats
    results_dir = "resultats_finaux_auto_organisation"
    os.makedirs(results_dir, exist_ok=True)
    
    # Sauvegarde des résultats complets
    results_file = os.path.join(results_dir, "resultats_avances_complets.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        # Conversion pour sérialisation JSON
        serializable_results = json.loads(
            json.dumps(results, default=lambda obj: 
                      obj.tolist() if isinstance(obj, np.ndarray) 
                      else str(obj) if isinstance(obj, datetime) 
                      else obj)
        )
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    # Génération du rapport final
    report_path = os.path.join(results_dir, "resultats_auto_organisation_complets.md")
    network.generate_report(
        title="Résultats Complets de l'Intégration des Trois Mécanismes d'Auto-Organisation",
        save_path=report_path
    )
    
    print("-" * 80)
    print("RÉSULTATS FINAUX:")
    print(f"Précision - Entraînement: {results['training']['accuracy']:.4f}")
    print(f"Précision - Évaluation: {results['evaluation']['accuracy']:.4f}")
    print(f"Précision - Test: {results['test']['accuracy']:.4f}")
    print(f"Indice d'auto-organisation: {network.organization_metrics['organization_index']:.4f}")
    print("-" * 80)
    print(f"Rapport détaillé sauvegardé dans: {report_path}")
    print(f"Résultats complets sauvegardés dans: {results_file}")
    print("=" * 80)
    
    return results

if __name__ == "__main__":
    main()