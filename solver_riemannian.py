from dataclasses import dataclass, field

import numpy as np
import pymanopt
from pymanopt.manifolds import SpecialOrthogonalGroup


@dataclass
class RiemannianResult:
    rotations: list[np.ndarray]
    final_cost: float
    iter_costs: np.ndarray


def solve_problem_riemannian(
    n: int,
    edges: list[tuple[int, int]],
    measurements: list[np.ndarray],
    initial_point: np.ndarray | None = None,
    log_iterations: bool = False,
    max_iterations: int = 500,
) -> RiemannianResult:
    print("Generating Riemannian optimization problem... ", end='', flush=True)

    # Generate Manifold SO(3)^n
    manifold = SpecialOrthogonalGroup(n=3, k=n)

    # Precompute edge indexing and stacked measurements
    edge_i = np.zeros(shape=len(edges), dtype=np.int32)
    edge_j = np.zeros(shape=len(edges), dtype=np.int32)
    for k in range(len(edges)):
        # Subtract 1 because array is 0-indexed but edges are 1-indexed
        edge_i[k] = edges[k][0] - 1
        edge_j[k] = edges[k][1] - 1
    measurements_stacked = np.stack(measurements)

    # Create cost function
    @pymanopt.function.numpy(manifold)
    def cost(R_stacked):
        Ri = R_stacked[edge_i] # len(edges) x 3 x 3
        Rj = R_stacked[edge_j] # len(edges) x 3 x 3
        return -2.0 * np.sum(np.trace(np.transpose(Rj, (0,2,1)) @ Ri @ measurements_stacked, axis1=1, axis2=2), axis=0)

    # Euclidean gradient of cost function
    @pymanopt.function.numpy(manifold)
    def euclidean_gradient(R_stacked):
        Ri = R_stacked[edge_i]
        Rj = R_stacked[edge_j]
        grad = np.zeros(shape=(n, 3, 3))
        np.add.at(grad, edge_i, -2 * Rj @ np.transpose(measurements_stacked, (0,2,1)))
        np.add.at(grad, edge_j, -2 * Ri @ measurements_stacked)
        return grad

    problem = pymanopt.Problem(manifold, cost, euclidean_gradient=euclidean_gradient)
    optimizer = pymanopt.optimizers.ConjugateGradient(
        verbosity=0,
        log_verbosity=2 if log_iterations else 0,
        max_iterations=max_iterations,
    )
    print("Done!")

    print("Solving Riemannian optimization problem... ", end='', flush=True)
    if initial_point is None:
        initial_point = manifold.random_point()
    result = optimizer.run(problem, initial_point=initial_point)
    print("Done!")

    iter_costs = np.array([])
    if log_iterations:
        iter_costs = np.asarray(result.log["iterations"].get("cost", []), dtype=float)

    return RiemannianResult(
        rotations=list(np.unstack(result.point)),
        final_cost=float(result.cost),
        iter_costs=iter_costs,
    )