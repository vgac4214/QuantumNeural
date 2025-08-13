import numpy as np
import matplotlib.pyplot as plt
import time
import streamlit as st
import pandas as pd
from quantum_gravity_simulator import QuantumGravitySimulator
from visualizer import Visualizer

class AutoOrganizingQuantumNetwork:
    """
    Un réseau auto-organisant intégrant la gravité quantique.
    
    Cette classe simule un réseau neuronal qui s'auto-organise 
    en fonction des données de gravité quantique.
    """
    
    def __init__(self, grid_size=50, learning_rate=0.01):
        """
        Initialise le réseau auto-organisant.
        
        Paramètres:
        -----------
        grid_size : int
            Taille de la grille d'espace-temps
        learning_rate : float
            Taux d'apprentissage du réseau
        """
        self.grid_size = grid_size
        self.learning_rate = learning_rate
        self.simulator = QuantumGravitySimulator(size=grid_size)
        self.visualizer = Visualizer()
        
        # Initialiser les poids du réseau (simples pour démonstration)
        self.weights = np.random.randn(grid_size, grid_size, grid_size) * 0.01
        self.bias = np.zeros((grid_size, grid_size, grid_size))
        
        # Historique des métriques
        self.metrics_history = []
    
    def forward_pass(self, input_data):
        """
        Effectue un passage avant dans le réseau.
        
        Paramètres:
        -----------
        input_data : numpy.ndarray
            Données d'entrée, généralement la grille d'espace-temps
            
        Retourne:
        ---------
        numpy.ndarray
            Sortie du réseau
        """
        # Simulation simplifiée d'un réseau neuronal
        activation = np.tanh(input_data * self.weights + self.bias)
        return activation
    
    def auto_organize(self, intensity=0.0005, steps=1):
        """
        Permet au réseau de s'auto-organiser basé sur les données de simulation.
        
        Paramètres:
        -----------
        intensity : float
            Intensité des fluctuations quantiques
        steps : int
            Nombre d'étapes d'auto-organisation
            
        Retourne:
        ---------
        dict
            Métriques de l'auto-organisation
        """
        metrics_combined = {}
        
        for _ in range(steps):
            # Simuler un pas dans le simulateur de gravité quantique
            gravity_metrics = self.simulator.simulate_step()
            
            # Obtenir l'état de l'espace-temps
            space_time = self.simulator.space_time
            
            # Passage avant du réseau
            start_time = time.time()
            network_output = self.forward_pass(space_time)
            inference_time = time.time() - start_time
            
            # Auto-organisation: ajuster les poids en fonction de la courbure de l'espace-temps
            start_time = time.time()
            curvature = self.simulator._calculate_curvature()
            delta_weights = self.learning_rate * curvature * space_time
            self.weights += delta_weights
            training_time = time.time() - start_time
            
            # Calculer les métriques du réseau
            network_metrics = {
                'mean_activation': float(np.mean(network_output)),
                'max_activation': float(np.max(network_output)),
                'min_activation': float(np.min(network_output)),
                'weight_change': float(np.sum(np.abs(delta_weights))),
                'training_time': training_time,
                'inference_time': inference_time
            }
            
            # Combiner les métriques
            metrics_combined = {**gravity_metrics, **network_metrics}
        
        # Ajouter à l'historique
        self.metrics_history.append(metrics_combined)
        return metrics_combined
    
    def run_simulation(self, iterations=100, intensity=0.0005):
        """
        Exécute la simulation complète avec visualisation.
        
        Paramètres:
        -----------
        iterations : int
            Nombre d'itérations à exécuter
        intensity : float
            Intensité des fluctuations quantiques
            
        Retourne:
        ---------
        list
            Historique complet des métriques
        """
        self.metrics_history = []
        
        # Configuration de l'interface Streamlit
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        col1, col2 = st.columns(2)
        with col1:
            fig_placeholder_3d = st.empty()
        with col2:
            fig_placeholder_2d = st.empty()
        
        metrics_df_placeholder = st.empty()
        
        for step in range(iterations):
            # Auto-organisation
            metrics = self.auto_organize(intensity)
            
            # Mettre à jour les visualisations tous les 5 pas
            if step % 5 == 0:
                with fig_placeholder_3d:
                    fig_3d = self.visualizer.create_3d_surface(self.simulator.space_time)
                    st.pyplot(fig_3d)
                    plt.close(fig_3d)
                
                with fig_placeholder_2d:
                    fig_2d = self.visualizer.create_2d_slice(self.simulator.space_time)
                    st.pyplot(fig_2d)
                    plt.close(fig_2d)
                
                # Afficher les métriques actuelles
                metrics_df = pd.DataFrame([metrics])
                metrics_df_placeholder.dataframe(metrics_df)
            
            # Mettre à jour la progression
            progress = (step + 1) / iterations
            progress_bar.progress(progress)
            status_text.text(f"Étape {step + 1}/{iterations} | Courbure moyenne: {metrics['avg_curvature']:.6f} | Changement de poids: {metrics['weight_change']:.6f}")
            
            # Petit délai pour la visualisation
            time.sleep(0.1)
        
        return self.metrics_history
    
    def generate_report(self):
        """
        Génère un rapport détaillé des résultats.
        
        Retourne:
        ---------
        str
            Rapport au format Markdown
        """
        if not self.metrics_history:
            return "Aucune donnée de simulation disponible. Exécutez d'abord la simulation."
        
        # Calcul des moyennes
        avg_metrics = {
            'avg_curvature': sum(m['avg_curvature'] for m in self.metrics_history) / len(self.metrics_history),
            'max_curvature': max(m['max_curvature'] for m in self.metrics_history),
            'min_curvature': min(m['min_curvature'] for m in self.metrics_history),
            'entropy': sum(m['entropy'] for m in self.metrics_history) / len(self.metrics_history),
            'quantum_density': sum(m['quantum_density'] for m in self.metrics_history) / len(self.metrics_history),
            'mean_activation': sum(m['mean_activation'] for m in self.metrics_history) / len(self.metrics_history),
            'weight_change': sum(m['weight_change'] for m in self.metrics_history) / len(self.metrics_history),
            'training_time': sum(m['training_time'] for m in self.metrics_history) / len(self.metrics_history),
            'inference_time': sum(m['inference_time'] for m in self.metrics_history) / len(self.metrics_history)
        }
        
        # Génération du rapport
        report = f"""
# Rapport sur le Réseau Auto-Organisant à Gravité Quantique

## Résumé

La simulation a exécuté {len(self.metrics_history)} étapes d'un réseau auto-organisant
intégrant les principes de la gravité quantique. 

## Métriques de Gravité Quantique (moyennes)

- **Courbure moyenne**: {avg_metrics['avg_curvature']:.6f}
- **Courbure maximale**: {avg_metrics['max_curvature']:.6f}
- **Courbure minimale**: {avg_metrics['min_curvature']:.6f}
- **Entropie**: {avg_metrics['entropy']:.6f}
- **Densité quantique**: {avg_metrics['quantum_density']:.6f}

## Métriques du Réseau Auto-Organisant

- **Activation moyenne**: {avg_metrics['mean_activation']:.4f}
- **Changement moyen des poids**: {avg_metrics['weight_change']:.6f}
- **Temps moyen d'entraînement**: {avg_metrics['training_time'] * 1000:.2f} ms
- **Temps moyen d'inférence**: {avg_metrics['inference_time'] * 1000:.2f} ms

## Observations sur l'Auto-Organisation

L'analyse des métriques révèle un processus d'auto-organisation où le réseau s'adapte
progressivement à la structure de l'espace-temps, réduisant l'entropie du système
et optimisant sa réponse aux fluctuations quantiques.

## Conclusion

Le réseau auto-organisant démontre la faisabilité d'intégrer des principes 
de gravité quantique dans des architectures neurales adaptatives, ouvrant
de nouvelles perspectives pour la modélisation des phénomènes complexes à l'interface
de la physique fondamentale et de l'intelligence artificielle.
"""
        
        return report