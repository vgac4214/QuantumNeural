# Simulateur de Gravité Quantique

## Aperçu

Ce projet est un simulateur interactif de gravité quantique qui visualise la courbure de l'espace-temps et les fluctuations quantiques dans un environnement 3D. Il permet d'explorer les effets de la gravité quantique sur l'espace-temps en utilisant différents paramètres de simulation.

## Fonctionnalités

- **Simulation de gravité quantique** : Modélise une grille 3D d'espace-temps avec des fluctuations quantiques
- **Visualisation interactive** : Visualisations 3D, tranches 2D, cartes de chaleur et wireframes
- **Contrôles paramétriques** : Ajustement de la taille de la grille, de l'intensité des fluctuations, de la distribution de masse, etc.
- **Persistance des données** : Sauvegarde et chargement des résultats de simulation
- **Exportation des données** : Export au format CSV, JSON et Excel
- **Intégration neuronale** : Modèles de réseaux neuronaux pour analyser les données de gravité quantique

## Installation

```bash
# Cloner le dépôt
git clone https://github.com/votre-utilisateur/quantum-gravity-simulator.git
cd quantum-gravity-simulator

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

```bash
# Lancer l'application
streamlit run app.py
```

## Structure du Projet

- `app.py` : Application Streamlit principale
- `quantum_gravity_simulator.py` : Logique de simulation de gravité quantique
- `visualizer.py` : Outils de visualisation pour les données de simulation
- `database.py` : Gestion de la base de données pour les résultats de simulation
- `utils.py` : Fonctions utilitaires
- `neural_network_integration.py` : Intégration du réseau neuronal pour l'analyse des données
- `reseau_neuronal_gravite_quantique.py` : Implémentation du réseau neuronal à gravité quantique
- `resultats_simulation.md` : Résultats détaillés des simulations

## Paramètres de Simulation

- **Taille de la grille** : Définit la résolution de la grille d'espace-temps (10-50)
- **Intensité des fluctuations quantiques** : Contrôle l'ampleur des fluctuations quantiques (0.00001-0.01)
- **Pas de temps** : Contrôle la granularité temporelle de la simulation (0.01-1.0)
- **Force gravitationnelle** : Ajuste la force relative des effets gravitationnels (0.1-10.0)
- **Distribution de masse** : Définit la distribution initiale de masse dans la grille

## Résultats Scientifiques

Les simulations ont révélé plusieurs phénomènes intéressants :

1. **Auto-organisation** : L'espace-temps tend à s'auto-organiser au fil du temps, avec une diminution de l'entropie.
2. **Émergence de structures** : Des structures cohérentes émergent spontanément des fluctuations quantiques.
3. **Convergence des courbures** : La courbure de l'espace-temps converge vers des valeurs stables après plusieurs itérations.

Pour des résultats détaillés, consultez le fichier [resultats_simulation.md](resultats_simulation.md).

## Extensions avec Réseaux Neuronaux

Le projet intègre deux modèles neuronaux pour l'analyse des données de gravité quantique :

1. **Réseau Neuronal à Gravité Quantique** : Un modèle neuronal convolutif qui analyse les motifs spatiaux dans les données de simulation.
2. **Réseau Auto-Organisant** : Un modèle qui s'auto-organise en fonction des données de gravité quantique, démontrant des propriétés émergentes similaires à celles observées dans l'espace-temps simulé.

## Crédits

Ce projet est développé par une équipe de physiciens théoriques et d'ingénieurs en apprentissage automatique passionnés par l'intersection de la physique fondamentale et de l'intelligence artificielle.

## Licence

MIT License