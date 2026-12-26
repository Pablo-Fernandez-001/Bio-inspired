"""Positive-weight, full-covariance CMA-ES, written for reading and experimentation.

NumPy supplies arrays and symmetric eigendecomposition, not the optimizer.
This example is unconstrained and omits active updates, restarts, and automatic
termination heuristics. Reference: https://arxiv.org/abs/1604.00772
"""

# CASE STUDY: SEARCH A NARROW VALLEY WITH COORDINATED PARAMETERS
#
# PROBLEM AND INPUTS
# Choose two real coordinates [x, y], without imposed box bounds.
# Rotate the coordinates: u=(x+y)/sqrt(2), v=(x-y)/sqrt(2).
# Minimize f(x,y)=u^2 + 100*v^2.
# Changes across the v direction are much more costly than along u.
# The unique optimum is [0, 0], with cost 0; [1, 1] has cost 2.
#
# DEFAULT SEARCH PARAMETERS
# Initial mean: [3, 3]; initial sigma: 1; generations: 150; random seed: 7.
# For two variables, six offspring are sampled and three contribute positive
# recombination weights. NumPy supplies the matrix operations.
#
# CANDIDATE AND DISTRIBUTION FORMATS
# A candidate is a real vector [x, y].
# Distribution state contains mean m, scalar sigma, and a 2 x 2 matrix C.
# Initially C = [[1, 0], [0, 1]]; actual sampling covariance is sigma^2 * C.
# Correlations learned in C coordinate changes in x and y along the tilted valley.
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize the evaluator's finite scalar cost while adapting mean, covariance,
# and global step size from successful samples.
# Output contains best_position, best_value, mean, covariance, sigma, history,
# evaluations, and offspring_count. Defaults make 1 + 6*150 = 901 calls.
# This educational version has no bounds, restarts, active covariance updates,
# or automatic stopping rule beyond the requested generation budget.

import math

import numpy as np


def rotated_ellipsoid(position):
    # The narrow valley is tilted: successful changes must coordinate x and y.
    x, y = position
    along, across = (x+y)/math.sqrt(2), (x-y)/math.sqrt(2)
    return float(along**2 + 100*across**2)


def run(objective, initial_mean, sigma=1.0, generations=150, seed=7):
    mean = np.asarray(initial_mean, dtype=float).copy()
    if (mean.ndim != 1 or mean.size == 0 or not np.all(np.isfinite(mean))
            or not math.isfinite(sigma) or sigma <= 0
            or not isinstance(generations, int) or generations < 1):
        raise ValueError("Use a finite nonempty mean, positive sigma, and integer generations >= 1.")

    def evaluate(point):
        value = float(objective(point))
        if not math.isfinite(value):
            raise ValueError("The objective must return a finite cost.")
        return value

    n = mean.size
    offspring_count = 4 + int(3*math.log(n))
    parent_count = offspring_count // 2
    weights = np.log(parent_count + 0.5) - np.log(np.arange(1, parent_count+1))
    weights /= weights.sum()
    # Effective parent count measures how concentrated the recombination weights are.
    mu_eff = 1 / float(weights @ weights)
    cc = (4 + mu_eff/n) / (n + 4 + 2*mu_eff/n)
    cs = (mu_eff + 2) / (n + mu_eff + 5)
    c1 = 2 / ((n+1.3)**2 + mu_eff)
    cmu = min(1-c1, 2*(mu_eff-2+1/mu_eff) / ((n+2)**2 + mu_eff))
    damping = 1 + 2*max(0, math.sqrt((mu_eff-1)/(n+1))-1) + cs
    chi_n = math.sqrt(n)*(1 - 1/(4*n) + 1/(21*n*n))
    covariance = np.eye(n)
    path_sigma, path_c = np.zeros(n), np.zeros(n)
    rng = np.random.default_rng(seed)
    best_position, best_value = mean.copy(), evaluate(mean)
    history = [best_value]

    for generation in range(generations):
        # C = B diag(eigenvalues) B^T. Floor tiny eigenvalues to keep sampling valid.
        eigenvalues, basis = np.linalg.eigh((covariance + covariance.T)/2)
        eigenvalues = np.maximum(eigenvalues, 1e-30)
        covariance = (basis * eigenvalues) @ basis.T
        scales = np.sqrt(eigenvalues)
        inverse_sqrt = (basis / scales) @ basis.T
        z = rng.standard_normal((offspring_count, n))
        steps = z @ (basis * scales).T
        candidates = mean + sigma*steps
        costs = np.array([evaluate(point) for point in candidates])
        order = np.argsort(costs, kind="stable")
        if costs[order[0]] < best_value:
            best_position = candidates[order[0]].copy()
            best_value = float(costs[order[0]])
        selected_steps = steps[order[:parent_count]]
        weighted_step = weights @ selected_steps
        mean += sigma*weighted_step

        # Whiten the mean step so the scale path measures progress independently of C.
        path_sigma = (1-cs)*path_sigma + math.sqrt(cs*(2-cs)*mu_eff)*(inverse_sqrt @ weighted_step)
        path_norm = float(np.linalg.norm(path_sigma))
        corrected_norm = path_norm / math.sqrt(1-(1-cs)**(2*(generation+1)))
        h_sigma = float(corrected_norm / chi_n < 1.4 + 2/(n+1))
        path_c = (1-cc)*path_c + h_sigma*math.sqrt(cc*(2-cc)*mu_eff)*weighted_step
        # The correction retains covariance variance when a long scale path closes the gate.
        rank_one = np.outer(path_c, path_c) + (1-h_sigma)*cc*(2-cc)*covariance
        rank_mu = (selected_steps.T * weights) @ selected_steps
        covariance = (1-c1-cmu)*covariance + c1*rank_one + cmu*rank_mu
        sigma *= math.exp((cs/damping)*(path_norm/chi_n-1))
        if not math.isfinite(sigma) or sigma <= 0 or not np.all(np.isfinite(covariance)):
            raise ArithmeticError("Numerical state failed; reduce the run or rescale the objective inputs.")
        history.append(best_value)

    return {"best_position": best_position.tolist(), "best_value": best_value,
            "mean": mean.tolist(), "covariance": covariance, "sigma": sigma,
            "history": history, "evaluations": 1 + offspring_count*generations,
            "offspring_count": offspring_count}


def main():
    result = run(rotated_ellipsoid, [3, 3], generations=150)
    print("CMA-ES: minimize a rotated ellipsoid; optimum at [0, 0]")
    for generation in range(0, len(result["history"]), 25):
        print(f"Generation {generation:3}: best cost {result['history'][generation]:.6e}")
    print("Best point:", result["best_position"])
    print("Sigma:", result["sigma"])
    print("Covariance shape matrix (actual sampling covariance is sigma^2 * C):")
    print(result["covariance"])
    print("Evaluations:", result["evaluations"])


if __name__ == "__main__":
    main()
