from dataclasses import dataclass
import numpy as np
import cvxpy as cp


@dataclass
class ConvexResult:
    rotations: list[np.ndarray]
    eigenvalues: np.ndarray   # all 3n eigenvalues of Z, sorted descending
    problem_value: float      # SDP optimal value (lower bound on original objective)


def solve_problem_convex(n:int, edges:list[tuple[int,int]], measurements:list[np.ndarray]) -> ConvexResult:
    print("Generating convex optimization problem... ", end='', flush=True)
    # Assemble measurement matrix
    C = np.zeros(shape=(3*n, 3*n))
    for k in range(len(edges)):
        edge = edges[k]
        i = edge[0]
        j = edge[1]
        Rij_noisy = measurements[k]
        C[3*(i-1)+0 : 3*(i-1)+3, 3*(j-1)+0 : 3*(j-1)+3] = Rij_noisy
        C[3*(j-1)+0 : 3*(j-1)+3, 3*(i-1)+0 : 3*(i-1)+3] = Rij_noisy.T
    
    # Create decision variable
    Z = cp.Variable(shape=(3*n,3*n))

    # Create constraints
    constraints = []
    constraints += [Z >> 0]
    for i in range(n):
        constraints += [Z[3*i+0 : 3*i+3, 3*i+0 : 3*i+3] == np.eye(3)]
    
    # Create optimization problem
    objective = cp.Minimize(-cp.trace(Z@C))
    problem = cp.Problem(objective, constraints)
    print("Done!")

    # Solve problem
    print("Solving convex optimization problem... ", end='', flush=True)
    problem.solve(solver=cp.CLARABEL)
    print("Done! (%s, value = %.2E)" % (problem.status, problem.value))
    
    # Factor matrix
    eigenvalues, eigenvectors = np.linalg.eigh(Z.value)
    eig_sort = np.argsort(eigenvalues)
    eig_sort = eig_sort[::-1]
    eigenvalues = eigenvalues[eig_sort]
    eigenvectors = eigenvectors[:, eig_sort]
    for i in range(len(eigenvalues)):
        # print("Eigenvalue %f:\n\t" % eigenvalues[i])
        # print(eigenvectors[:,i].T)
        pass
    print("Eigenvalue gap l4/l3 = %.2E" % (eigenvalues[3]/eigenvalues[2]))
    R = np.diag(np.sqrt(eigenvalues[0:3])) @ eigenvectors[:,0:3].T
    if np.linalg.det(R[:, 0:3]) < 0:
        R[0, :] *= -1

    # Round each rotation
    rotations = []
    for i in range(n):
        Ri = R[:,3*i+0 : 3*i+3]
        U, s, Vh = np.linalg.svd(Ri)
        Ri_corrected = U@Vh
        rotations.append(Ri_corrected)

    return ConvexResult(
        rotations=rotations,
        eigenvalues=eigenvalues,
        problem_value=float(problem.value),
    )