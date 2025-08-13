import os
import sqlite3
import json
from datetime import datetime
import pandas as pd

class Database:
    """
    Database class for storing simulation results.
    
    This class provides methods for saving and retrieving simulation results
    using SQLite as the backend.
    """
    
    def __init__(self, db_file="quantum_gravity_simulations.db"):
        """
        Initialize the database connection.
        
        Parameters:
        -----------
        db_file : str
            Path to the SQLite database file
        """
        self.db_file = db_file
        self._create_tables()
    
    def _create_tables(self):
        """Create the necessary database tables if they don't exist."""
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Create simulations table
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS simulations (
                id TEXT PRIMARY KEY,
                name TEXT,
                timestamp TEXT,
                parameters TEXT,
                avg_curvature REAL,
                max_curvature REAL,
                min_curvature REAL,
                std_curvature REAL,
                total_energy REAL,
                entropy REAL,
                quantum_density REAL
            )
            ''')
            
            # Create metrics table for detailed time series data
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                simulation_id TEXT,
                step INTEGER,
                timestamp TEXT,
                avg_curvature REAL,
                max_curvature REAL,
                min_curvature REAL,
                std_curvature REAL,
                total_energy REAL,
                entropy REAL,
                quantum_density REAL,
                FOREIGN KEY (simulation_id) REFERENCES simulations(id)
            )
            ''')
            
            conn.commit()
        except sqlite3.Error as e:
            print(f"Database error: {e}")
        finally:
            if conn:
                conn.close()
    
    def save_simulation(self, simulation_id, name, parameters, metrics):
        """
        Save simulation results to the database.
        
        Parameters:
        -----------
        simulation_id : str
            Unique identifier for the simulation
        name : str
            User-defined name for the simulation
        parameters : dict
            Dictionary of simulation parameters
        metrics : list of dict
            List of dictionaries containing metrics for each simulation step
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Compute average metrics
            if metrics:
                avg_metrics = {
                    'avg_curvature': sum(m['avg_curvature'] for m in metrics) / len(metrics),
                    'max_curvature': max(m['max_curvature'] for m in metrics),
                    'min_curvature': min(m['min_curvature'] for m in metrics),
                    'std_curvature': sum(m['std_curvature'] for m in metrics) / len(metrics),
                    'total_energy': sum(m['total_energy'] for m in metrics) / len(metrics),
                    'entropy': sum(m['entropy'] for m in metrics) / len(metrics),
                    'quantum_density': sum(m['quantum_density'] for m in metrics) / len(metrics)
                }
            else:
                avg_metrics = {
                    'avg_curvature': 0,
                    'max_curvature': 0,
                    'min_curvature': 0,
                    'std_curvature': 0,
                    'total_energy': 0,
                    'entropy': 0,
                    'quantum_density': 0
                }
            
            # Insert into simulations table
            cursor.execute('''
            INSERT OR REPLACE INTO simulations 
            (id, name, timestamp, parameters, avg_curvature, max_curvature, min_curvature, 
             std_curvature, total_energy, entropy, quantum_density)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                simulation_id,
                name,
                datetime.now().isoformat(),
                json.dumps(parameters),
                avg_metrics['avg_curvature'],
                avg_metrics['max_curvature'],
                avg_metrics['min_curvature'],
                avg_metrics['std_curvature'],
                avg_metrics['total_energy'],
                avg_metrics['entropy'],
                avg_metrics['quantum_density']
            ))
            
            # Insert detailed metrics
            for step, metric in enumerate(metrics):
                cursor.execute('''
                INSERT INTO metrics 
                (simulation_id, step, timestamp, avg_curvature, max_curvature, min_curvature, 
                 std_curvature, total_energy, entropy, quantum_density)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    simulation_id,
                    step,
                    metric.get('timestamp', datetime.now().isoformat()),
                    metric.get('avg_curvature', 0),
                    metric.get('max_curvature', 0),
                    metric.get('min_curvature', 0),
                    metric.get('std_curvature', 0),
                    metric.get('total_energy', 0),
                    metric.get('entropy', 0),
                    metric.get('quantum_density', 0)
                ))
            
            conn.commit()
        except sqlite3.Error as e:
            print(f"Database error: {e}")
        finally:
            if conn:
                conn.close()
    
    def get_simulation(self, simulation_id):
        """
        Retrieve a simulation by its ID.
        
        Parameters:
        -----------
        simulation_id : str
            Unique identifier for the simulation
            
        Returns:
        --------
        dict
            Dictionary containing simulation data and metrics
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get simulation data
            cursor.execute('SELECT * FROM simulations WHERE id = ?', (simulation_id,))
            simulation = cursor.fetchone()
            
            if not simulation:
                return None
            
            # Convert to dictionary
            sim_dict = dict(simulation)
            sim_dict['parameters'] = json.loads(sim_dict['parameters'])
            
            # Get detailed metrics
            cursor.execute('SELECT * FROM metrics WHERE simulation_id = ? ORDER BY step', (simulation_id,))
            metrics = [dict(row) for row in cursor.fetchall()]
            
            sim_dict['metrics'] = metrics
            
            return sim_dict
        except sqlite3.Error as e:
            print(f"Database error: {e}")
            return None
        finally:
            if conn:
                conn.close()
    
    def get_recent_simulations(self, limit=5):
        """
        Retrieve the most recent simulations.
        
        Parameters:
        -----------
        limit : int
            Maximum number of simulations to retrieve
            
        Returns:
        --------
        list of dict
            List of dictionaries containing simulation data
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
            SELECT id, name, timestamp, avg_curvature, max_curvature
            FROM simulations
            ORDER BY timestamp DESC
            LIMIT ?
            ''', (limit,))
            
            simulations = [dict(row) for row in cursor.fetchall()]
            
            return simulations
        except sqlite3.Error as e:
            print(f"Database error: {e}")
            return []
        finally:
            if conn:
                conn.close()
    
    def get_simulation_metrics(self, simulation_id):
        """
        Retrieve all metrics for a specific simulation.
        
        Parameters:
        -----------
        simulation_id : str
            Unique identifier for the simulation
            
        Returns:
        --------
        list of dict
            List of dictionaries containing metrics for each simulation step
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('''
            SELECT * FROM metrics
            WHERE simulation_id = ?
            ORDER BY step
            ''', (simulation_id,))
            
            metrics = [dict(row) for row in cursor.fetchall()]
            
            return metrics
        except sqlite3.Error as e:
            print(f"Database error: {e}")
            return []
        finally:
            if conn:
                conn.close()
    
    def delete_simulation(self, simulation_id):
        """
        Delete a simulation and its metrics from the database.
        
        Parameters:
        -----------
        simulation_id : str
            Unique identifier for the simulation
            
        Returns:
        --------
        bool
            True if successful, False otherwise
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            # Delete metrics first due to foreign key constraint
            cursor.execute('DELETE FROM metrics WHERE simulation_id = ?', (simulation_id,))
            
            # Delete simulation record
            cursor.execute('DELETE FROM simulations WHERE id = ?', (simulation_id,))
            
            conn.commit()
            return True
        except sqlite3.Error as e:
            print(f"Database error: {e}")
            return False
        finally:
            if conn:
                conn.close()
