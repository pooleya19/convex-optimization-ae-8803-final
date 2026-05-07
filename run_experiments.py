import os
import time
from contextlib import contextmanager, redirect_stdout
import io

import numpy as np

from problem_generator import generate_problem, evaluate_objective_function, calculate_error_from_true
from solver_convex import solve_problem_convex
from solver_riemannian import solve_problem_riemannian


@contextmanager
def suppress_prints():
    buf = io.StringIO()
    with redirect_stdout(buf):
        yield


def generate_random_SO3(rng: np.random.Generator, n: int) -> np.ndarray:
    pts = np.zeros(shape=(n, 3, 3))
    for i in range(n):
        A = rng.standard_normal((3, 3))
        U, _, Vh = np.linalg.svd(A)
        if np.linalg.det(U @ Vh) < 0:
            U[:, -1] *= -1
        pts[i] = U @ Vh
    return pts


def generate_spanning_tree_rotations(n: int, edges: list[tuple[int, int]], measurements: list[np.ndarray]) -> np.ndarray:
    R = np.zeros(shape=(n, 3, 3))
    R[0] = np.eye(3)
    set_done = set([1])
    set_remaining = set(range(2,n+1))

    # While some nodes remain uninitialized
    while len(set_remaining) > 0:
        node_added = False
        # Iterate through all edges
        for k in range(len(edges)):
            i,j = edges[k]
            if i in set_done and j in set_remaining:
                Rij = measurements[k]
                R[j-1] = R[i-1] @ Rij
                set_done.add(j)
                set_remaining.remove(j)
                node_added = True
            elif j in set_done and i in set_remaining:
                Rji = measurements[k].T
                R[i-1] = R[j-1] @ Rji
                set_done.add(i)
                set_remaining.remove(i)
                node_added = True
        
        if len(set_remaining) > 0 and not node_added:
            # Some nodes remain unadded but we have already checked all edges - failure
            raise RuntimeError("Graph is discsonnected. Failed to initialize spanning-tree.")
    
    return R

# Run  experiment 1: eigenvalue ratios and accuracy vs noise
def experiment_1_performance_vs_noise(data_folder_path:str):
    # Experiment parameters
    sigmas = np.logspace(np.log10(0.01), np.log10(1.3), 20)
    n = 15
    num_trials = 5
    # num_trials = 1
    # num_edges = n * (n-1) / 2
    num_edges = 100
    base_seed = 0

    eig_top4 =                  np.zeros(shape=(len(sigmas), num_trials, 4))
    obj_func_true_true =        np.zeros(shape=(len(sigmas), num_trials))
    obj_func_true_convex =      np.zeros(shape=(len(sigmas), num_trials))
    obj_func_true_riemannian =  np.zeros(shape=(len(sigmas), num_trials))
    obj_func_noisy_true =       np.zeros(shape=(len(sigmas), num_trials))
    obj_func_noisy_convex =     np.zeros(shape=(len(sigmas), num_trials))
    obj_func_noisy_riemannian = np.zeros(shape=(len(sigmas), num_trials))
    error_convex =              np.zeros(shape=(len(sigmas), num_trials))
    error_riemannian =          np.zeros(shape=(len(sigmas), num_trials))

    for i in range(len(sigmas)):
        sigma = sigmas[i]
        for t in range(num_trials):
            seed = base_seed + i * num_trials + t
            rng = np.random.default_rng(seed)
            R_true, edges, true_measurements, noisy_measurements = generate_problem(rng, n, num_edges, sigma)
            with suppress_prints():
                result_convex = solve_problem_convex(n, edges, noisy_measurements)
                result_riemannian = solve_problem_riemannian(n, edges, noisy_measurements)
            R_convex = result_convex.rotations
            R_riemannian = result_riemannian.rotations

            eig_top4[i, t] =                 result_convex.eigenvalues[:4]
            obj_func_true_true[i,t] =        evaluate_objective_function(R_true, edges, true_measurements)
            obj_func_true_convex[i,t] =      evaluate_objective_function(R_convex, edges, true_measurements)
            obj_func_true_riemannian[i,t] =  evaluate_objective_function(R_riemannian, edges, true_measurements)
            obj_func_noisy_true[i,t] =       evaluate_objective_function(R_true, edges, noisy_measurements)
            obj_func_noisy_convex[i,t] =     evaluate_objective_function(R_convex, edges, noisy_measurements)
            obj_func_noisy_riemannian[i,t] = evaluate_objective_function(R_riemannian, edges, noisy_measurements)
            error_convex[i, t] =             calculate_error_from_true(R_true, R_convex)
            error_riemannian[i, t] =         calculate_error_from_true(R_true, R_riemannian)

            print("Experiment 1 (sigma=%.3f, trial=%g): l4/l3=%.2E, obj_func_convex=%.3f, obj_func_riemannian=%.3f"
                  % (sigma, t, eig_top4[i, t, 3]/eig_top4[i, t, 2], obj_func_noisy_convex[i, t], obj_func_noisy_riemannian[i, t]))

    out_path = os.path.join(data_folder_path, "exp1_tightness_vs_noise.npz")
    np.savez(
        out_path,
        sigmas=sigmas,
        n=n,
        num_edges=num_edges,
        eig_top4=eig_top4,
        obj_func_true_true=obj_func_true_true,
        obj_func_true_convex=obj_func_true_convex,
        obj_func_true_riemannian=obj_func_true_riemannian,
        obj_func_noisy_true=obj_func_noisy_true,
        obj_func_noisy_convex=obj_func_noisy_convex,
        obj_func_noisy_riemannian=obj_func_noisy_riemannian,
        error_convex=error_convex,
        error_riemannian=error_riemannian,
    )
    print("Saved experiment 1 to %s." % out_path)


# Run experiment 2: runtime + accuracy vs n
def experiment_2_performance_vs_n(data_folder_path:str):
    ns = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    # ns = np.array([5, 10, 15, 20, 25, 30])
    sigma = 0.3
    num_trials = 3
    # num_trials = 1
    base_seed = 0

    time_convex =               np.zeros(shape=(len(ns), num_trials))
    time_riemannian =           np.zeros(shape=(len(ns), num_trials))
    obj_func_true_true =        np.zeros(shape=(len(ns), num_trials))
    obj_func_true_convex =      np.zeros(shape=(len(ns), num_trials))
    obj_func_true_riemannian =  np.zeros(shape=(len(ns), num_trials))
    obj_func_noisy_true =       np.zeros(shape=(len(ns), num_trials))
    obj_func_noisy_convex =     np.zeros(shape=(len(ns), num_trials))
    obj_func_noisy_riemannian = np.zeros(shape=(len(ns), num_trials))
    error_convex =              np.zeros(shape=(len(ns), num_trials))
    error_riemannian =          np.zeros(shape=(len(ns), num_trials))

    for i in range(len(ns)):
        n = int(ns[i])
        num_edges = n * (n-1) / 2
        for t in range(num_trials):
            seed = base_seed + i * num_trials + t
            rng = np.random.default_rng(seed)
            R_true, edges, true_measurements, noisy_measurements = generate_problem(rng, n, num_edges, sigma)

            with suppress_prints():
                t0 = time.perf_counter()
                result_convex = solve_problem_convex(n, edges, noisy_measurements)
                time_convex[i, t] = time.perf_counter() - t0

                t0 = time.perf_counter()
                result_riemannian = solve_problem_riemannian(n, edges, noisy_measurements)
                time_riemannian[i, t] = time.perf_counter() - t0
            R_convex = result_convex.rotations
            R_riemannian = result_riemannian.rotations


            obj_func_true_true[i,t] =        evaluate_objective_function(R_true, edges, true_measurements)
            obj_func_true_convex[i,t] =      evaluate_objective_function(R_convex, edges, true_measurements)
            obj_func_true_riemannian[i,t] =  evaluate_objective_function(R_riemannian, edges, true_measurements)
            obj_func_noisy_true[i,t] =       evaluate_objective_function(R_true, edges, noisy_measurements)
            obj_func_noisy_convex[i,t] =     evaluate_objective_function(R_convex, edges, noisy_measurements)
            obj_func_noisy_riemannian[i,t] = evaluate_objective_function(R_riemannian, edges, noisy_measurements)
            error_convex[i, t] =             calculate_error_from_true(R_true, R_convex)
            error_riemannian[i, t] =         calculate_error_from_true(R_true, R_riemannian)

            print("Experiment 2 (n=%g, trial=%g): convex time=%.3f, riemannian time=%.3f, obj_func_convex=%.3f, obj_func_riemannian=%.3f"
                  % (n, t, time_convex[i,t], time_riemannian[i,t], obj_func_noisy_convex[i,t], obj_func_noisy_riemannian[i,t]))

    out_path = os.path.join(data_folder_path, "exp2_runtime_vs_n.npz")
    np.savez(
        out_path,
        ns=ns,
        sigma=sigma,
        time_convex=time_convex,
        time_riemannian=time_riemannian,
        obj_func_true_true=obj_func_true_true,
        obj_func_true_convex=obj_func_true_convex,
        obj_func_true_riemannian=obj_func_true_riemannian,
        obj_func_noisy_true=obj_func_noisy_true,
        obj_func_noisy_convex=obj_func_noisy_convex,
        obj_func_noisy_riemannian=obj_func_noisy_riemannian,
        error_convex=error_convex,
        error_riemannian=error_riemannian,
    )
    print("Saved experiment 2 to %s." % out_path)


# Run experiment 3: objective function vs iteration
def experiment_3_convergence_curves(data_folder_path:str):
    n = 20
    sigma = 0.1
    num_inits = 10
    num_edges = n * (n-1) / 2
    max_iterations = 200
    base_seed = 0

    rng = np.random.default_rng(base_seed)
    R_true, edges, true_measurements, noisy_measurements = generate_problem(rng, n, num_edges, sigma)

    with suppress_prints():
        result_convex = solve_problem_convex(n, edges, noisy_measurements)
    obj_func_noisy_convex = evaluate_objective_function(result_convex.rotations, edges, noisy_measurements)
    obj_func_noisy_true = evaluate_objective_function(R_true, edges, noisy_measurements)

    histories = []
    final_obj_funcs = np.zeros(num_inits)
    for k in range(num_inits):
        init_rng = np.random.default_rng(base_seed + 1 + k)
        x0 = generate_random_SO3(init_rng, n)
        with suppress_prints():
            result_riemannian = solve_problem_riemannian(
                n, edges, noisy_measurements,
                initial_point=x0,
                log_iterations=True,
                max_iterations=max_iterations,
            )
        histories.append(result_riemannian.iter_costs + 6 * num_edges)
        final_obj_funcs[k] = evaluate_objective_function(result_riemannian.rotations, edges, noisy_measurements)

        print("Experiment 3 (init=%g): iters=%g, obj_func_riemannian=%.3f"
              % (k, len(histories[k]), final_obj_funcs[k]))

    max_len = max(len(h) for h in histories)
    cost_matrix = np.full((num_inits, max_len), np.nan)
    for k in range(num_inits):
        cost_matrix[k, :len(histories[k])] = histories[k]

    out_path = os.path.join(data_folder_path, "exp3_convergence_curves.npz")
    np.savez(
        out_path,
        n=n,
        sigma=sigma,
        cost_matrix=cost_matrix,
        final_objs=final_obj_funcs,
        obj_func_noisy_convex=obj_func_noisy_convex,
        obj_func_noisy_true=obj_func_noisy_true,
    )
    print("Saved experiment 3 to %s." % out_path)


# Run experiment 4: initialization sensitivity
def experiment_4_init_sensitivity(data_folder_path:str):
    n = 20
    sigma = 1.2
    num_inits = 50
    # num_edges = n * (n-1) / 2
    num_edges = 190
    max_iterations = 500
    base_seed = 0

    out_path = os.path.join(data_folder_path, "exp4_init_sensitivity.npz")

    rng = np.random.default_rng(base_seed)
    R_true, edges, true_measurements, noisy_measurements = generate_problem(rng, n, num_edges, sigma)

    with suppress_prints():
        result_convex = solve_problem_convex(n, edges, noisy_measurements)
    obj_func_noisy_convex = evaluate_objective_function(result_convex.rotations, edges, noisy_measurements)
    print("Experiment 4: obj_func_convex=%.4f" % obj_func_noisy_convex)

    x0_tree = generate_spanning_tree_rotations(n, edges, noisy_measurements)
    with suppress_prints():
        result_riemannian = solve_problem_riemannian(
            n, edges, noisy_measurements, initial_point=x0_tree, max_iterations=max_iterations,
        )
    obj_func_noisy_riemannian_tree = evaluate_objective_function(result_riemannian.rotations, edges, noisy_measurements)
    print("Experiment 4: obj_func_riemannian_truee=%.4f" % obj_func_noisy_riemannian_tree)

    obj_func_noisy_riemannian_random = np.zeros(num_inits)
    for k in range(num_inits):
        init_rng = np.random.default_rng(base_seed + 1 + k)
        x0 = generate_random_SO3(init_rng, n)
        with suppress_prints():
            result_riemannian = solve_problem_riemannian(
                n, edges, noisy_measurements, initial_point=x0, max_iterations=max_iterations,
            )
        obj_func_noisy_riemannian_random[k] = evaluate_objective_function(result_riemannian.rotations, edges, noisy_measurements)
        print("Experiment 4 (iter=%2g): obj_func_noisy_riemannian_iter=%.4f"
            % (k, obj_func_noisy_riemannian_random[k]))

    np.savez(
        out_path,
        n=n,
        sigma=sigma,
        obj_func_noisy_riemannian_random=obj_func_noisy_riemannian_random,
        obj_func_noisy_convex=obj_func_noisy_convex,
        obj_func_noisy_riemannian_tree=obj_func_noisy_riemannian_tree,
    )
    print("Saved experiment 4 to %s." % out_path)


def main():
    # Init data folder
    data_folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_folder_path, exist_ok=True)
    
    # Run experiments
    # experiment_1_performance_vs_noise(data_folder_path)
    # experiment_2_performance_vs_n(data_folder_path)
    # experiment_3_convergence_curves(data_folder_path)
    experiment_4_init_sensitivity(data_folder_path)


if __name__ == "__main__":
    main()
