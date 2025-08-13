"""
Module d'heuristiques avancées pour la résolution des puzzles ARC
Implémentation des stratégies d'optimisation recommandées
"""

import numpy as np
import random
from typing import List, Dict, Tuple, Any, Optional
from enum import Enum

class TransformationType(Enum):
    """Types de transformations possibles pour les puzzles ARC"""
    IDENTITY = 0
    ROTATION = 1
    REFLECTION = 2
    COLOR_MAPPING = 3
    EXPANSION = 4
    CONTRACTION = 5
    PATTERN_COMPLETION = 6
    OBJECT_ADDITION = 7
    OBJECT_REMOVAL = 8
    BORDER_ADDITION = 9
    SYMMETRIZATION = 10
    NOISE_ADDITION = 11
    COMBINATION = 12

class PuzzleFeature(Enum):
    """Caractéristiques détectables dans les puzzles ARC"""
    SPARSE = 0
    DENSE = 1
    SYMMETRIC = 2
    ORDERED = 3
    RANDOM = 4
    REPETITIVE = 5
    CONNECTED = 6
    DISCONNECTED = 7
    UNIFORM = 8
    DIVERSE = 9
    GEOMETRIC = 10
    ABSTRACT = 11

class AdvancedHeuristics:
    """
    Classe implémentant des heuristiques avancées avec méta-apprentissage
    pour résoudre les puzzles ARC
    """
    
    def __init__(self):
        """Initialise l'ensemble des heuristiques et le système de méta-apprentissage"""
        # Dictionnaire des heuristiques disponibles
        self.heuristics = {
            'identity': self._apply_identity,
            'rotation': self._apply_rotation,
            'reflection': self._apply_reflection,
            'color_mapping': self._apply_color_mapping,
            'pattern_extension': self._apply_pattern_extension,
            'symmetrization': self._apply_symmetrization,
            'object_detection': self._apply_object_operations,
            'region_attention': self._apply_region_attention,
            'border_transformation': self._apply_border_transformation,
            'background_fill': self._apply_background_fill,
        }
        
        # Poids initiaux pour le méta-apprentissage (seront ajustés)
        self.heuristic_weights = {
            'identity': 0.5,
            'rotation': 0.6,
            'reflection': 0.55,
            'color_mapping': 0.65,
            'pattern_extension': 0.7,
            'symmetrization': 0.6,
            'object_detection': 0.75,
            'region_attention': 0.8,
            'border_transformation': 0.5,
            'background_fill': 0.45,
        }
        
        # Mémoire d'apprentissage
        self.success_history = {h: [] for h in self.heuristics.keys()}
        
    def predict(self, input_grid: np.ndarray, examples: List[Dict[str, Any]] = None) -> np.ndarray:
        """
        Prédit la sortie pour une grille d'entrée en utilisant le méta-apprentissage
        
        Args:
            input_grid: Grille d'entrée à transformer
            examples: Exemples d'entraînement (paires entrée-sortie)
            
        Returns:
            Grille de sortie prédite
        """
        # Extraction des caractéristiques du puzzle
        features = self._extract_features(input_grid)
        
        # Sélection des meilleures heuristiques basée sur les caractéristiques
        selected_heuristics = self._select_heuristics(features, input_grid, examples)
        
        # Application des heuristiques sélectionnées et combinaison des résultats
        results = []
        weights = []
        
        for heuristic_name, weight in selected_heuristics:
            try:
                result = self.heuristics[heuristic_name](input_grid, examples)
                results.append(result)
                weights.append(weight)
            except Exception as e:
                print(f"Erreur lors de l'application de l'heuristique {heuristic_name}: {e}")
        
        if not results:  # Cas où aucune heuristique n'a fonctionné
            return input_grid.copy()  # Identité par défaut
            
        # Combinaison des résultats avec vote pondéré
        return self._combine_predictions(results, weights, input_grid.shape)
        
    def update_weights(self, heuristic_name: str, success_rate: float):
        """
        Met à jour les poids des heuristiques en fonction des taux de succès
        
        Args:
            heuristic_name: Nom de l'heuristique
            success_rate: Taux de succès (0 à 1)
        """
        if heuristic_name in self.heuristic_weights:
            # Ajouter à l'historique
            self.success_history[heuristic_name].append(success_rate)
            
            # Mise à jour du poids (moyenne glissante)
            history = self.success_history[heuristic_name][-10:]  # 10 derniers résultats
            self.heuristic_weights[heuristic_name] = sum(history) / len(history)
    
    def _extract_features(self, grid: np.ndarray) -> Dict[PuzzleFeature, float]:
        """
        Extrait les caractéristiques d'une grille
        
        Args:
            grid: Grille à analyser
            
        Returns:
            Dictionnaire des caractéristiques
        """
        features = {}
        
        # Densité (proportion de cellules non nulles)
        density = np.count_nonzero(grid) / grid.size
        features[PuzzleFeature.SPARSE] = 1 - density
        features[PuzzleFeature.DENSE] = density
        
        # Symétrie
        features[PuzzleFeature.SYMMETRIC] = self._calculate_symmetry(grid)
        
        # Variété de valeurs
        unique_values = len(np.unique(grid))
        features[PuzzleFeature.UNIFORM] = 1.0 if unique_values <= 2 else 0.0
        features[PuzzleFeature.DIVERSE] = min(1.0, unique_values / 10.0)
        
        # Répétitivité (motifs répétés)
        features[PuzzleFeature.REPETITIVE] = self._detect_repetitive_patterns(grid)
        
        # Caractéristiques géométriques (alignements, formes)
        features[PuzzleFeature.GEOMETRIC] = self._detect_geometric_features(grid)
        
        # Connexité (éléments connectés ou isolés)
        features[PuzzleFeature.CONNECTED] = self._calculate_connectivity(grid)
        features[PuzzleFeature.DISCONNECTED] = 1 - features[PuzzleFeature.CONNECTED]
        
        return features
    
    def _select_heuristics(self, features: Dict[PuzzleFeature, float], 
                           input_grid: np.ndarray, 
                           examples: List[Dict[str, np.ndarray]] = None) -> List[Tuple[str, float]]:
        """
        Sélectionne les meilleures heuristiques en fonction des caractéristiques
        
        Args:
            features: Caractéristiques extraites
            input_grid: Grille d'entrée
            examples: Exemples d'entraînement
            
        Returns:
            Liste de tuples (nom_heuristique, poids)
        """
        selected = []
        
        # Règles basées sur les caractéristiques
        if features.get(PuzzleFeature.SYMMETRIC, 0) > 0.7:
            selected.append(('symmetrization', self.heuristic_weights['symmetrization']))
            selected.append(('reflection', self.heuristic_weights['reflection']))
            
        if features.get(PuzzleFeature.SPARSE, 0) > 0.8:
            selected.append(('object_detection', self.heuristic_weights['object_detection']))
            
        if features.get(PuzzleFeature.REPETITIVE, 0) > 0.6:
            selected.append(('pattern_extension', self.heuristic_weights['pattern_extension']))
            
        if features.get(PuzzleFeature.GEOMETRIC, 0) > 0.5:
            selected.append(('rotation', self.heuristic_weights['rotation']))
            selected.append(('border_transformation', self.heuristic_weights['border_transformation']))
            
        if features.get(PuzzleFeature.DENSE, 0) > 0.7:
            selected.append(('color_mapping', self.heuristic_weights['color_mapping']))
            selected.append(('background_fill', self.heuristic_weights['background_fill']))
            
        # Toujours inclure l'attention régionale et l'identité comme options
        selected.append(('region_attention', self.heuristic_weights['region_attention']))
        selected.append(('identity', self.heuristic_weights['identity']))
        
        # Si nous avons des exemples, utiliser l'apprentissage
        if examples and len(examples) > 0:
            for heuristic_name in self.heuristics.keys():
                success_count = 0
                total = 0
                
                for example in examples:
                    if 'input' in example and 'output' in example:
                        input_ex = example['input']
                        expected_output = example['output']
                        
                        # Tester l'heuristique sur cet exemple
                        try:
                            predicted = self.heuristics[heuristic_name](np.array(input_ex), [])
                            
                            # Calculer la précision sur cet exemple
                            if predicted.shape == np.array(expected_output).shape:
                                accuracy = np.mean(predicted == np.array(expected_output))
                                if accuracy > 0.5:  # Considéré comme succès si >50% correct
                                    success_count += 1
                                total += 1
                        except:
                            pass
                
                # Mettre à jour le poids si nous avons testé sur des exemples
                if total > 0:
                    success_rate = success_count / total
                    self.update_weights(heuristic_name, success_rate)
                    
                    # Ajouter à la sélection si bon résultat sur les exemples
                    if success_rate > 0.3 and (heuristic_name, self.heuristic_weights[heuristic_name]) not in selected:
                        selected.append((heuristic_name, self.heuristic_weights[heuristic_name]))
        
        # Trier par poids décroissant
        return sorted(selected, key=lambda x: x[1], reverse=True)
    
    def _combine_predictions(self, results: List[np.ndarray], weights: List[float], 
                             output_shape: Tuple[int, ...]) -> np.ndarray:
        """
        Combine plusieurs prédictions en une seule sortie finale
        
        Args:
            results: Liste des grilles prédites
            weights: Poids correspondants
            output_shape: Forme attendue de la sortie
            
        Returns:
            Grille combinée
        """
        # Si toutes les grilles ont la même taille
        if all(r.shape == output_shape for r in results):
            # Pour chaque position, choisir la valeur la plus fréquente, pondérée par les poids
            combined = np.zeros(output_shape, dtype=int)
            
            for i in range(output_shape[0]):
                for j in range(output_shape[1]):
                    # Compter les votes pondérés pour chaque valeur
                    value_votes = {}
                    for idx, result in enumerate(results):
                        value = result[i, j]
                        if value not in value_votes:
                            value_votes[value] = 0
                        value_votes[value] += weights[idx]
                    
                    # Choisir la valeur avec le plus de votes
                    combined[i, j] = max(value_votes.items(), key=lambda x: x[1])[0]
                    
            return combined
        else:
            # Si les tailles sont différentes, prendre le résultat avec le poids le plus élevé
            best_idx = np.argmax(weights)
            return results[best_idx]
    
    # Implémentation des différentes heuristiques
    
    def _apply_identity(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Retourne la grille inchangée"""
        return grid.copy()
    
    def _apply_rotation(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique une rotation à la grille"""
        # Essayer différentes rotations et choisir la meilleure
        rotations = [
            grid.copy(),  # 0°
            np.rot90(grid, 1),  # 90°
            np.rot90(grid, 2),  # 180°
            np.rot90(grid, 3),  # 270°
        ]
        
        # Si nous avons des exemples, essayer de déduire la bonne rotation
        if examples and len(examples) > 0:
            for example in examples:
                if 'input' in example and 'output' in example:
                    input_ex = np.array(example['input'])
                    expected = np.array(example['output'])
                    
                    # Vérifier quelle rotation donne le meilleur résultat
                    best_score = -1
                    best_rotation = 0
                    
                    for i, rot_input in enumerate([input_ex, np.rot90(input_ex, 1), 
                                                np.rot90(input_ex, 2), np.rot90(input_ex, 3)]):
                        rot_output = np.rot90(input_ex, i)
                        if rot_output.shape == expected.shape:
                            score = np.mean(rot_output == expected)
                            if score > best_score:
                                best_score = score
                                best_rotation = i
                    
                    if best_score > 0.5:  # Si une bonne rotation trouvée
                        return np.rot90(grid, best_rotation)
        
        # Sans indication claire, utiliser l'heuristique de symétrie
        symmetry_scores = [self._calculate_symmetry(r) for r in rotations]
        best_idx = np.argmax(symmetry_scores)
        return rotations[best_idx]
    
    def _apply_reflection(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique une réflexion à la grille (horizontale ou verticale)"""
        # Calculer les options
        reflections = [
            grid.copy(),  # identité
            np.fliplr(grid),  # réflexion horizontale
            np.flipud(grid),  # réflexion verticale
            np.flipud(np.fliplr(grid))  # double réflexion
        ]
        
        # Analyser les exemples pour trouver la meilleure réflexion
        if examples and len(examples) > 0:
            for example in examples:
                if 'input' in example and 'output' in example:
                    input_ex = np.array(example['input'])
                    expected = np.array(example['output'])
                    
                    # Vérifier quelle réflexion donne le meilleur résultat
                    options = [
                        input_ex,
                        np.fliplr(input_ex),
                        np.flipud(input_ex),
                        np.flipud(np.fliplr(input_ex))
                    ]
                    
                    best_score = -1
                    best_idx = 0
                    
                    for i, opt in enumerate(options):
                        if opt.shape == expected.shape:
                            score = np.mean(opt == expected)
                            if score > best_score:
                                best_score = score
                                best_idx = i
                    
                    if best_score > 0.5:  # Si une bonne réflexion trouvée
                        return reflections[best_idx]
        
        # Sans indication claire, choisir selon les caractéristiques
        symmetry_scores = [self._calculate_symmetry(r) for r in reflections]
        best_idx = np.argmax(symmetry_scores)
        return reflections[best_idx]
    
    def _apply_color_mapping(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique une transformation de valeurs (mapping de couleurs)"""
        unique_values = np.unique(grid)
        result = grid.copy()
        
        # Déduire le mapping de couleurs à partir des exemples
        color_map = {}
        
        if examples and len(examples) > 0:
            for example in examples:
                if 'input' in example and 'output' in example:
                    input_ex = np.array(example['input'])
                    output_ex = np.array(example['output'])
                    
                    if input_ex.shape == output_ex.shape:
                        # Parcourir les éléments correspondants pour trouver le mapping
                        for idx in np.ndindex(input_ex.shape):
                            in_val = input_ex[idx]
                            out_val = output_ex[idx]
                            
                            # Enregistrer ou valider le mapping
                            if in_val in color_map:
                                if color_map[in_val] != out_val:
                                    # Mapping incohérent, ignorer cet exemple
                                    break
                            else:
                                color_map[in_val] = out_val
        
        # Si mapping trouvé, l'appliquer
        if color_map:
            for old_val, new_val in color_map.items():
                result[grid == old_val] = new_val
            return result
        
        # Stratégies génériques si pas de mapping clair
        
        # 1. Inversion des valeurs
        if len(unique_values) > 1:
            max_val = np.max(unique_values)
            result_inversion = max_val - grid
            
            # 2. Cycle de valeurs
            result_cycle = grid.copy()
            for i, val in enumerate(unique_values):
                next_val = unique_values[(i + 1) % len(unique_values)]
                result_cycle[grid == val] = next_val
                
            # Choisir la stratégie qui maximise le contraste
            std_inversion = np.std(result_inversion)
            std_cycle = np.std(result_cycle)
            
            if std_inversion > std_cycle:
                return result_inversion
            else:
                return result_cycle
        
        return result
    
    def _apply_pattern_extension(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Détecte et étend les motifs répétés"""
        result = grid.copy()
        
        # Détecter si la grille contient des motifs répétitifs
        repetition_score = self._detect_repetitive_patterns(grid)
        
        if repetition_score > 0.4:  # Seuil de détection
            # Trouver les régions d'intérêt (où se trouvent les motifs)
            regions = self._find_regions_of_interest(grid)
            
            for region in regions:
                x1, y1, x2, y2 = region
                pattern = grid[x1:x2+1, y1:y2+1]
                
                # Étendre le modèle dans les zones vides
                for i in range(grid.shape[0] - pattern.shape[0] + 1):
                    for j in range(grid.shape[1] - pattern.shape[1] + 1):
                        # Vérifier si la zone est principalement vide (0)
                        target_region = grid[i:i+pattern.shape[0], j:j+pattern.shape[1]]
                        if np.count_nonzero(target_region) < target_region.size * 0.3:
                            # Copier le motif avec une probabilité
                            if random.random() < 0.5:
                                result[i:i+pattern.shape[0], j:j+pattern.shape[1]] = pattern
        
        return result
    
    def _apply_symmetrization(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique une symétrie à la grille"""
        result = grid.copy()
        
        # Déterminer le type de symétrie à appliquer
        h, w = grid.shape
        
        # Symétrie horizontale
        if w % 2 == 0:  # Largeur paire
            mid = w // 2
            result[:, mid:] = np.fliplr(result[:, :mid])
        
        # Symétrie verticale
        if h % 2 == 0:  # Hauteur paire
            mid = h // 2
            result[mid:, :] = np.flipud(result[:mid, :])
        
        # Symétrie diagonale
        if h == w:  # Grille carrée
            for i in range(h):
                for j in range(i+1, w):
                    result[j, i] = result[i, j]
        
        return result
    
    def _apply_object_operations(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Détecte et manipule des objets dans la grille"""
        result = grid.copy()
        
        # Identifier les objets (composantes connexes)
        objects = self._identify_objects(grid)
        
        if not objects:
            return result
            
        # Analyser les exemples pour comprendre les transformations d'objets
        if examples and len(examples) > 0:
            # Déterminer si les objets sont déplacés, dupliqués, supprimés, etc.
            for example in examples:
                if 'input' in example and 'output' in example:
                    input_ex = np.array(example['input'])
                    output_ex = np.array(example['output'])
                    
                    input_objects = self._identify_objects(input_ex)
                    output_objects = self._identify_objects(output_ex)
                    
                    if len(input_objects) > 0 and len(output_objects) > 0:
                        # Cas simple: duplication des objets
                        if len(output_objects) > len(input_objects):
                            # Dupliquer des objets dans notre résultat
                            for obj in objects:
                                # Trouver des positions libres pour dupliquer
                                obj_mask = obj['mask']
                                duplicated = self._duplicate_object(result, obj_mask)
                                if duplicated is not None:
                                    result = duplicated
                                    
                        # Cas simple: suppression des objets
                        elif len(output_objects) < len(input_objects):
                            # Supprimer des objets (aléatoirement pour l'instant)
                            if len(objects) > 1:
                                obj_to_remove = random.choice(objects)
                                result[obj_to_remove['mask']] = 0
        
        return result
    
    def _apply_region_attention(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique l'attention par région (focus sur zones importantes)"""
        result = grid.copy()
        
        # Identifier les régions d'intérêt
        roi = self._find_regions_of_interest(grid)
        
        if not roi:
            return result
        
        # Appliquer des transformations spécifiques à chaque région
        for region in roi:
            x1, y1, x2, y2 = region
            
            # Extraction de la région
            region_grid = grid[x1:x2+1, y1:y2+1]
            
            # Appliquer une transformation spécifique à cette région
            # (ici on teste plusieurs heuristiques et on prend la meilleure)
            transformed_regions = [
                self._apply_identity(region_grid),
                self._apply_color_mapping(region_grid),
                self._apply_symmetrization(region_grid)
            ]
            
            # Choisir la transformation qui maximise la différence significative
            best_score = -1
            best_region = region_grid
            
            for transformed in transformed_regions:
                if transformed.shape == region_grid.shape:
                    # Score basé sur la différence significative
                    diff = np.abs(transformed - region_grid)
                    score = np.sum(diff) / diff.size
                    
                    if score > best_score and score > 0.1:  # Changement significatif mais pas excessif
                        best_score = score
                        best_region = transformed
            
            # Appliquer la meilleure transformation à la région
            result[x1:x2+1, y1:y2+1] = best_region
        
        return result
    
    def _apply_border_transformation(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Applique des transformations aux bordures de la grille"""
        result = grid.copy()
        
        # Extraire les bordures
        top = grid[0, :]
        bottom = grid[-1, :]
        left = grid[:, 0]
        right = grid[:, -1]
        
        # Déterminer si les bordures doivent être modifiées
        # Basé sur les exemples ou les caractéristiques
        modify_border = False
        border_value = 0
        
        if examples and len(examples) > 0:
            for example in examples:
                if 'input' in example and 'output' in example:
                    input_ex = np.array(example['input'])
                    output_ex = np.array(example['output'])
                    
                    # Vérifier si les bordures sont modifiées dans l'exemple
                    if input_ex.shape == output_ex.shape:
                        in_top = input_ex[0, :]
                        out_top = output_ex[0, :]
                        
                        # Si la bordure supérieure change significativement
                        if np.mean(in_top != out_top) > 0.5:
                            modify_border = True
                            # Trouver la valeur dominante
                            values, counts = np.unique(out_top, return_counts=True)
                            border_value = values[np.argmax(counts)]
                            break
        
        # Alternative: détecter si la grille a une bordure
        if not modify_border:
            # Vérifier si les bords ont une valeur différente du centre
            center = grid[1:-1, 1:-1]
            center_values = np.unique(center)
            border_values = np.unique(np.concatenate([top, bottom, left, right]))
            
            # Si la bordure contient des valeurs différentes du centre
            if any(bv not in center_values for bv in border_values):
                modify_border = True
                border_value = border_values[0]
        
        # Appliquer la transformation de bordure si nécessaire
        if modify_border:
            # Ajouter ou remplacer la bordure
            result[0, :] = border_value
            result[-1, :] = border_value
            result[:, 0] = border_value
            result[:, -1] = border_value
        
        return result
    
    def _apply_background_fill(self, grid: np.ndarray, examples: List[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """Remplit l'arrière-plan (valeurs 0) avec une autre valeur"""
        result = grid.copy()
        
        # Identifier la valeur d'arrière-plan (généralement 0)
        background_value = 0
        background_count = np.sum(grid == background_value)
        
        # Vérifier si la grille a suffisamment d'arrière-plan
        if background_count > grid.size * 0.4:
            # Déterminer la nouvelle valeur d'arrière-plan
            new_bg_value = background_value
            
            # Chercher dans les exemples
            if examples and len(examples) > 0:
                for example in examples:
                    if 'input' in example and 'output' in example:
                        input_ex = np.array(example['input'])
                        output_ex = np.array(example['output'])
                        
                        # Vérifier les transformations de l'arrière-plan
                        if input_ex.shape == output_ex.shape:
                            bg_mask = (input_ex == background_value)
                            bg_output = output_ex[bg_mask]
                            
                            if len(bg_output) > 0:
                                values, counts = np.unique(bg_output, return_counts=True)
                                most_common = values[np.argmax(counts)]
                                
                                if most_common != background_value:
                                    new_bg_value = most_common
                                    break
            
            # Si aucun indice des exemples, utiliser une stratégie générique
            if new_bg_value == background_value:
                # Utiliser la valeur non-zéro la plus fréquente
                non_bg_values = grid[grid != background_value]
                if len(non_bg_values) > 0:
                    values, counts = np.unique(non_bg_values, return_counts=True)
                    new_bg_value = values[np.argmax(counts)]
            
            # Appliquer le changement d'arrière-plan
            if new_bg_value != background_value:
                result[grid == background_value] = new_bg_value
        
        return result
    
    # Méthodes utilitaires
    
    def _calculate_symmetry(self, grid: np.ndarray) -> float:
        """Calcule un score de symétrie pour la grille"""
        h, w = grid.shape
        symmetry_score = 0.0
        
        # Symétrie horizontale
        if w > 1:
            mid = w // 2
            left = grid[:, :mid]
            right = grid[:, -mid:] if w % 2 == 0 else grid[:, -(mid+1):]
            right_flipped = np.fliplr(right)
            
            if left.shape == right_flipped.shape:
                horiz_sym = np.mean(left == right_flipped)
                symmetry_score += horiz_sym
        
        # Symétrie verticale
        if h > 1:
            mid = h // 2
            top = grid[:mid, :]
            bottom = grid[-mid:, :] if h % 2 == 0 else grid[-(mid+1):, :]
            bottom_flipped = np.flipud(bottom)
            
            if top.shape == bottom_flipped.shape:
                vert_sym = np.mean(top == bottom_flipped)
                symmetry_score += vert_sym
        
        # Normaliser
        return symmetry_score / 2.0 if h > 1 and w > 1 else symmetry_score
    
    def _detect_repetitive_patterns(self, grid: np.ndarray) -> float:
        """Détecte la présence de motifs répétitifs dans la grille"""
        # Version simple: vérifier les similarités entre régions adjacentes
        h, w = grid.shape
        
        if h < 2 or w < 2:
            return 0.0
        
        # Subdiviser la grille en régions 2x2 (ou moins si dimensions impaires)
        regions = []
        for i in range(0, h, 2):
            for j in range(0, w, 2):
                if i + 1 < h and j + 1 < w:
                    regions.append(grid[i:i+2, j:j+2])
                elif i + 1 < h:
                    regions.append(grid[i:i+2, j:j+1])
                elif j + 1 < w:
                    regions.append(grid[i:i+1, j:j+2])
                else:
                    regions.append(grid[i:i+1, j:j+1])
        
        if len(regions) <= 1:
            return 0.0
        
        # Calculer les similarités entre régions
        similarity_sum = 0
        count = 0
        
        for i in range(len(regions)):
            for j in range(i+1, len(regions)):
                # Calculer la similarité entre deux régions
                r1 = regions[i]
                r2 = regions[j]
                
                # Si les dimensions correspondent
                if r1.shape == r2.shape:
                    similarity = np.mean(r1 == r2)
                    similarity_sum += similarity
                    count += 1
        
        return similarity_sum / count if count > 0 else 0.0
    
    def _detect_geometric_features(self, grid: np.ndarray) -> float:
        """Détecte des caractéristiques géométriques dans la grille"""
        # Vérifier les alignements, les formes régulières, etc.
        
        # 1. Alignements horizontaux et verticaux
        non_zero = grid > 0
        
        row_fill = np.mean(non_zero, axis=1)  # Proportion de remplissage par ligne
        col_fill = np.mean(non_zero, axis=0)  # Proportion de remplissage par colonne
        
        # Détecter les lignes/colonnes complètes ou vides
        row_pattern = np.abs(row_fill - 0.5) > 0.4  # Soit près de 0, soit près de 1
        col_pattern = np.abs(col_fill - 0.5) > 0.4
        
        alignment_score = (np.mean(row_pattern) + np.mean(col_pattern)) / 2
        
        # 2. Formes régulières (approximation)
        # Calculer le périmètre vs aire - les formes régulières ont un ratio spécifique
        from scipy import ndimage
        
        # Étiqueter les composantes connexes
        labeled, num_components = ndimage.label(non_zero)
        
        if num_components == 0:
            return alignment_score * 0.5  # Pas de composantes détectées
        
        # Calculer les périmètres et aires
        shape_scores = []
        
        for i in range(1, num_components + 1):
            component = (labeled == i)
            area = np.sum(component)
            
            # Approximation du périmètre par dilatation et soustraction
            dilated = ndimage.binary_dilation(component)
            perimeter = np.sum(dilated) - area
            
            if perimeter > 0 and area > 0:
                # Pour un carré, ce ratio est minimal
                ratio = perimeter / np.sqrt(area)
                # Normaliser pour avoir 1 pour un carré parfait
                normalized = min(1.0, 4 / ratio) if ratio > 0 else 0
                shape_scores.append(normalized)
        
        shape_score = np.mean(shape_scores) if shape_scores else 0
        
        # Combiner les scores
        return (alignment_score * 0.6 + shape_score * 0.4)
    
    def _calculate_connectivity(self, grid: np.ndarray) -> float:
        """Calcule un score de connectivité pour les éléments non nuls"""
        non_zero = grid > 0
        
        if np.sum(non_zero) == 0:
            return 0.0
        
        # Utiliser scipy pour calculer les composantes connexes
        from scipy import ndimage
        
        labeled, num_components = ndimage.label(non_zero)
        
        if num_components == 0:
            return 0.0
        
        # Si tout est connecté, le score est maximal
        if num_components == 1:
            return 1.0
        
        # Sinon, calculer le score basé sur le nombre de composantes 
        # par rapport au nombre total de cellules non nulles
        total_nonzero = np.sum(non_zero)
        return 1.0 / (1 + np.log(1 + num_components / np.sqrt(total_nonzero)))
    
    def _find_regions_of_interest(self, grid: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Trouve les régions d'intérêt dans la grille (rectangles englobants)"""
        non_zero = grid > 0
        
        if np.sum(non_zero) == 0:
            return []
        
        # Utiliser scipy pour trouver les composantes connexes
        from scipy import ndimage
        
        labeled, num_components = ndimage.label(non_zero)
        
        regions = []
        for i in range(1, num_components + 1):
            # Trouver les coordonnées de cette composante
            positions = np.where(labeled == i)
            
            if len(positions[0]) > 0:
                # Calcul du rectangle englobant
                min_x, max_x = np.min(positions[0]), np.max(positions[0])
                min_y, max_y = np.min(positions[1]), np.max(positions[1])
                
                regions.append((min_x, min_y, max_x, max_y))
        
        return regions
    
    def _identify_objects(self, grid: np.ndarray) -> List[Dict[str, Any]]:
        """Identifie les objets distincts dans la grille"""
        non_zero = grid > 0
        
        if np.sum(non_zero) == 0:
            return []
        
        # Utiliser scipy pour trouver les composantes connexes
        from scipy import ndimage
        
        labeled, num_components = ndimage.label(non_zero)
        
        objects = []
        for i in range(1, num_components + 1):
            # Créer un masque pour cet objet
            mask = (labeled == i)
            
            # Calculer des propriétés
            props = {
                'mask': mask,
                'area': np.sum(mask),
                'values': grid[mask],
                'center': ndimage.center_of_mass(mask)
            }
            
            objects.append(props)
        
        return objects
    
    def _duplicate_object(self, grid: np.ndarray, obj_mask: np.ndarray) -> Optional[np.ndarray]:
        """Duplique un objet dans une région libre de la grille"""
        result = grid.copy()
        
        # Trouver les dimensions de l'objet
        obj_coords = np.where(obj_mask)
        min_x, max_x = np.min(obj_coords[0]), np.max(obj_coords[0])
        min_y, max_y = np.min(obj_coords[1]), np.max(obj_coords[1])
        
        obj_height = max_x - min_x + 1
        obj_width = max_y - min_y + 1
        
        # Extraire l'objet
        obj_values = grid[min_x:max_x+1, min_y:max_y+1].copy()
        
        # Trouver une région libre pour la duplication
        h, w = grid.shape
        
        # Essayer plusieurs positions aléatoires
        for _ in range(10):  # Nombre maximum de tentatives
            new_x = random.randint(0, h - obj_height)
            new_y = random.randint(0, w - obj_width)
            
            # Vérifier si la région est principalement vide
            target_region = grid[new_x:new_x+obj_height, new_y:new_y+obj_width]
            target_mask = obj_mask[min_x:max_x+1, min_y:max_y+1]
            
            # Si la zone contient déjà des valeurs non nulles là où l'objet serait placé
            conflict = np.logical_and(target_region > 0, target_mask)
            
            if np.sum(conflict) < obj_values[target_mask].size * 0.2:  # Moins de 20% de conflit
                # Copier l'objet à la nouvelle position
                new_region = target_region.copy()
                new_region[target_mask] = obj_values[target_mask]
                result[new_x:new_x+obj_height, new_y:new_y+obj_width] = new_region
                return result
        
        # Si aucune position valide n'a été trouvée
        return None