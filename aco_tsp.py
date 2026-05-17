import numpy as np
from scipy.spatial.distance import cdist
import time

class AntColonyTSP:
    def __init__(self, cities, n_ants=20, n_iterations=100, 
                 alpha=1.0, beta=2.0, rho=0.5, Q=100):
        self.cities = np.array(cities)
        self.n_cities = len(cities)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        
        self.dist_matrix = cdist(self.cities, self.cities)
        np.fill_diagonal(self.dist_matrix, np.inf)
        self.heuristic = 1.0 / self.dist_matrix
        
        self.pheromone = np.ones((self.n_cities, self.n_cities)) * 0.1
        np.fill_diagonal(self.pheromone, 0)
        
        self.best_distance = float('inf')
        self.best_path = None
        self.history = []
    
    def _select_next_city(self, current, visited):
        unvisited = [c for c in range(self.n_cities) if c not in visited]
        if not unvisited:
            return None
        
        probs = []
        for city in unvisited:
            tau = self.pheromone[current][city] ** self.alpha
            eta = self.heuristic[current][city] ** self.beta
            probs.append(tau * eta)
        
        probs = np.array(probs) / sum(probs)
        next_city = np.random.choice(unvisited, p=probs)
        return int(next_city)  # ← convertir a int normal
    
    def _calculate_path_distance(self, path):
        distance = 0
        for i in range(self.n_cities):
            distance += self.dist_matrix[path[i]][path[(i+1) % self.n_cities]]
        return float(distance)  # ← convertir a float normal
    
    def _update_pheromones(self, all_paths, all_distances):
        self.pheromone *= (1 - self.rho)
        for path, dist in zip(all_paths, all_distances):
            deposit = self.Q / dist
            for i in range(self.n_cities):
                a = path[i]
                b = path[(i+1) % self.n_cities]
                self.pheromone[a][b] += deposit
                self.pheromone[b][a] += deposit
    
    def solve(self):
        """Ejecuta ACO y retorna resultados"""
        for iteration in range(self.n_iterations):
            all_paths = []
            all_distances = []
            
            for ant in range(self.n_ants):
                start = np.random.randint(self.n_cities)
                visited = [start]
                current = start
                
                for _ in range(self.n_cities - 1):
                    next_city = self._select_next_city(current, visited)
                    visited.append(next_city)
                    current = next_city
                
                path = visited
                distance = self._calculate_path_distance(path)
                
                all_paths.append(path)
                all_distances.append(distance)
                
                if distance < self.best_distance:
                    self.best_distance = float(distance)  # ← convertir a float
                    self.best_path = [int(c) for c in path]  # ← convertir todos a int
            
            self._update_pheromones(all_paths, all_distances)
            self.history.append(float(self.best_distance))  # ← convertir a float
        
        return self.best_path, self.best_distance, self.history


def generate_random_tsp_problem():
    """Genera un problema TSP aleatorio con número de ciudades entre 5 y 50"""
    n_cities = np.random.randint(5, 51)
    cities = np.random.rand(n_cities, 2) * 100
    return n_cities, cities


def run_aco_configuration(cities, config, config_name):
    """Ejecuta ACO con una configuración específica"""
    aco = AntColonyTSP(
        cities=cities,
        n_ants=config['n_ants'],
        n_iterations=config['n_iterations'],
        alpha=config['alpha'],
        beta=config['beta'],
        rho=config['rho'],
        Q=config['Q']
    )
    
    start_time = time.time()
    best_path, best_distance, history = aco.solve()
    execution_time = time.time() - start_time
    
    # Convertir history a floats normales y limitar para output
    history_clean = [float(h) for h in history]
    
    return {
        'config_name': config_name,
        'params': config,
        'best_distance': float(best_distance),
        'best_path': best_path,  # ya son ints
        'execution_time': execution_time,
        'history': history_clean,
        'initial_distance': float(history_clean[0]),
        'improvement_percent': ((history_clean[0] - best_distance) / history_clean[0]) * 100
    }


if __name__ == "__main__":
    # Generar problema aleatorio
    n_cities, cities = generate_random_tsp_problem()
    
    print("="*80)
    print("PROBLEMA TSP ALEATORIO GENERADO")
    print("="*80)
    print(f"n_cities={n_cities}")
    print(f"cities={[[float(c[0]), float(c[1])] for c in cities]}")
    print("="*80)
    print()
    
    # Tres configuraciones diferentes de parámetros
    configurations = [
        {
            'name': 'Config_Exploracion',
            'params': {
                'n_ants': max(15, n_cities // 2),
                'n_iterations': max(50, n_cities * 3),
                'alpha': 0.8,
                'beta': 3.0,
                'rho': 0.3,
                'Q': 100
            }
        },
        {
            'name': 'Config_Explotacion',
            'params': {
                'n_ants': max(30, n_cities),
                'n_iterations': max(80, n_cities * 5),
                'alpha': 2.0,
                'beta': 1.5,
                'rho': 0.7,
                'Q': 100
            }
        },
        {
            'name': 'Config_Equilibrada',
            'params': {
                'n_ants': max(20, int(n_cities / 1.5)),
                'n_iterations': max(65, n_cities * 4),
                'alpha': 1.2,
                'beta': 2.0,
                'rho': 0.5,
                'Q': 100
            }
        }
    ]
    
    # Ejecutar las tres configuraciones
    results = []
    for config in configurations:
        print(f"▶ Ejecutando {config['name']}...")
        result = run_aco_configuration(cities, config['params'], config['name'])
        results.append(result)
        print(f"  ✓ Completado en {result['execution_time']:.2f}s | Distancia: {result['best_distance']:.2f}")
        print()
    
    # Imprimir resultados en formato compacto para análisis
    print("\n" + "="*80)
    print("RESULTADOS COMPACTOS PARA ANÁLISIS")
    print("="*80)
    
    # Encabezado de datos del problema
    cities_clean = [[round(float(c[0]), 2), round(float(c[1]), 2)] for c in cities]
    print(f"PROBLEMA_DATA|n_cities={n_cities}|cities={cities_clean}")
    print()
    
    # Resultados de cada configuración
    for i, result in enumerate(results, 1):
        print(f"CONFIGURACION_{i}|{result['config_name']}")
        print(f"PARAMETROS|alpha={result['params']['alpha']}|beta={result['params']['beta']}|rho={result['params']['rho']}|ants={result['params']['n_ants']}|iterations={result['params']['n_iterations']}")
        print(f"RESULTADO|best_distance={result['best_distance']:.2f}|initial_distance={result['initial_distance']:.2f}|improvement={result['improvement_percent']:.2f}%|time={result['execution_time']:.2f}s")
        
        # BEST_PATH sin np.int64
        path_clean = [int(c) for c in result['best_path']]
        print(f"BEST_PATH|{path_clean}")
        
        # HISTORY sin np.float64, solo primeros 10 y ultimos 5
        hist_clean = [round(float(h), 2) for h in result['history']]
        if len(hist_clean) > 15:
            hist_str = str(hist_clean[:10])[:-1] + ", ... " + str(hist_clean[-5:])[1:]
        else:
            hist_str = str(hist_clean)
        print(f"HISTORY|{hist_str}")
        print("-"*80)
    
    # Tabla comparativa simple
    print("\nTABLA_COMPARATIVA")
    print("Configuracion\t\tDistancia\tMejora%\tTiempo(s)")
    for result in results:
        print(f"{result['config_name']:20s}\t{result['best_distance']:10.2f}\t{result['improvement_percent']:6.2f}\t{result['execution_time']:6.2f}")
    
    # Mejor configuración
    best_result = min(results, key=lambda x: x['best_distance'])
    print("\n" + "="*80)
    print(f"MEJOR_CONFIGURACION|{best_result['config_name']}|distancia={best_result['best_distance']:.2f}")
    print("="*80)