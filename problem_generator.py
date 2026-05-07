import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt


def generate_noisy_rotation(np_rng:np.random.Generator, sigma: float) -> np.ndarray:
    omega = np_rng.normal(loc=[0,0,0], scale=sigma, size=3)
    R_noise = Rotation.from_rotvec(omega).as_matrix()
    return R_noise


def random_uniform_rotation(np_rng:np.random.Generator) -> np.ndarray:
    """Return a uniformly random rotation matrix in SO(3) as a 3x3 ndarray."""
    return Rotation.random(rng=np_rng).as_matrix()


def generate_absolute_rotations(np_rng:np.random.Generator, n:int) -> list[np.ndarray]:
    rotations = []
    for i in range(n):
        rotation = random_uniform_rotation(np_rng)
        rotations.append(rotation)
    return rotations


def generate_graph_edges(np_rng:np.random.Generator, n:int, num_edges:int) -> list[tuple]:
    max_num_edges = n*(n-1)/2
    
    if num_edges > max_num_edges or num_edges < n-1:
        print("Requested %g edges when the number of edges should be between %g and %g (inclusive). Truncating." % (num_edges, n-1, max_num_edges))
        num_edges = min(max_num_edges, max(n-1, num_edges))
    
    # Init empty edge set
    edges = set()

    # Add edges from nodes 1 to n in a line
    for i in range(1,n):
        edges.add((i,i+1))

    # Randomly add edges until requested number is reached
    nodes = list(range(1,n+1))
    while len(edges) < num_edges:
        new_edge = tuple(sorted(np_rng.choice(nodes, 2, replace=False)))
        edges.add(new_edge)
    
    return sorted(edges)


def generate_rotation_measurements(np_rng:np.random.Generator, rotations:list[np.ndarray], edges:list[tuple], sigma:float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    measurements = []
    noisy_measurements = []
    for edge in edges:
        i = edge[0]
        j = edge[1]

        Ri = rotations[i-1]
        Rj = rotations[j-1]
        measurement = Ri.T @ Rj

        R_noise = generate_noisy_rotation(np_rng, sigma)
        noisy_measurement = measurement @ R_noise

        measurements.append(measurement)
        noisy_measurements.append(noisy_measurement)
    return measurements, noisy_measurements


def evaluate_objective_function(rotations:list[np.ndarray], edges:list[tuple], measurements:list[np.ndarray]) -> float:
    value = 0
    for k in range(len(edges)):
        edge = edges[k]
        i = edge[0]
        j = edge[1]
        Ri = rotations[i-1]
        Rj = rotations[j-1]
        Rij_noisy = measurements[k]

        value = value + np.square(np.linalg.norm(Ri @ Rij_noisy - Rj, ord="fro"))
    return value

def generate_problem(np_rng:np.random.Generator, num_nodes:int, num_edges:int, sigma:float) -> tuple[list[np.ndarray], list[tuple[int,int]], list[np.ndarray], list[np.ndarray]]:
    rotations = generate_absolute_rotations(np_rng, num_nodes)
    edges = generate_graph_edges(np_rng, num_nodes, num_edges)
    measurements, noisy_measurements = generate_rotation_measurements(np_rng, rotations, edges, sigma)
    return rotations, edges, measurements, noisy_measurements


def demo(np_rng:np.random.Generator):
    n = 5
    num_edges = 7
    measurement_sigma = 1

    rotations = generate_absolute_rotations(np_rng, n)
    edges = generate_graph_edges(np_rng, n, num_edges)
    _, rotation_measurements = generate_rotation_measurements(np_rng, rotations, edges, measurement_sigma)

    for i in range(n):
        print("Rotation %g:" % (i+1))
        print(rotations[i])
    for i in range(len(edges)):
        print("Edge (%g,%g):" % (edges[i][0], edges[i][1]))
        print(rotation_measurements[i])

    
def validate_noise_sampling(np_rng:np.random.Generator):
    n = 5
    num_edges = 10

    measurement_sigmas = np.logspace(-2, 2, 100)
    values = np.zeros(shape=len(measurement_sigmas))
    samples = 1000
    for i in range(len(measurement_sigmas)):
        measurement_sigma = measurement_sigmas[i]
        value_sum = 0
        rotations = generate_absolute_rotations(np_rng, n)
        edges = generate_graph_edges(np_rng, n, num_edges)
        for j in range(samples):
            _, measurements = generate_rotation_measurements(np_rng, rotations, edges, measurement_sigma)
            value = evaluate_objective_function(rotations, edges, measurements)
            value_sum = value_sum + value
        value_avg = value_sum / samples
        values[i] = value_avg
    
    plt.figure("Results")
    plt.plot(measurement_sigmas, values)
    plt.xscale("log")
    plt.show()


def calculate_error_from_true(rotations_true:list[np.ndarray], rotations:list[np.ndarray]) -> float:
    error = 0
    Q = rotations_true[0] @ rotations[0].T
    for i in range(len(rotations_true)):
        error = error + np.linalg.norm(rotations_true[i] - Q @ rotations[i], ord="fro")
    return error