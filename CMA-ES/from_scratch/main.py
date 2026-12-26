"""Positive-weight full-covariance CMA-ES using lists and explicit Jacobi rotations.

CASE STUDY: minimize ((x+y)/sqrt(2))^2 + 100*((x-y)/sqrt(2))^2.
The minimum is zero at [0, 0]. No optimizer or matrix package is imported.
"""

import math
import random


def dot(first, second):
    return math.fsum(a * b for a, b in zip(first, second, strict=True))


def matvec(matrix, vector):
    return [dot(row, vector) for row in matrix]


def symmetric_eigen(matrix):
    """Return eigenvalues and column eigenvectors of a small symmetric matrix."""
    n = len(matrix)
    if (not n or any(len(row) != n for row in matrix)
            or any(not math.isfinite(x) for row in matrix for x in row)):
        raise ValueError("Use a finite, nonempty square matrix.")
    if any(not math.isclose(matrix[i][j], matrix[j][i], rel_tol=1e-12, abs_tol=1e-30)
           for i in range(n) for j in range(n)):
        raise ValueError("The eigensolver requires a symmetric matrix.")
    values = [[(matrix[i][j] + matrix[j][i]) / 2 for j in range(n)] for i in range(n)]
    basis = [[float(i == j) for j in range(n)] for i in range(n)]
    # Each orthogonal rotation removes the largest off-diagonal entry.
    for _ in range(100 * n * n):
        if n == 1:
            break
        p, q = max(((i, j) for i in range(n) for j in range(i + 1, n)),
                   key=lambda pair: abs(values[pair[0]][pair[1]]))
        scale = max(max(abs(values[i][i]) for i in range(n)), 1e-300)
        if abs(values[p][q]) <= 1e-14 * scale:
            break
        app, aqq, apq = values[p][p], values[q][q], values[p][q]
        angle = 0.5 * math.atan2(2 * apq, aqq - app)
        c, s = math.cos(angle), math.sin(angle)
        for k in range(n):
            if k not in (p, q):
                akp, akq = values[k][p], values[k][q]
                values[k][p] = values[p][k] = c * akp - s * akq
                values[k][q] = values[q][k] = s * akp + c * akq
            bkp, bkq = basis[k][p], basis[k][q]
            basis[k][p], basis[k][q] = c * bkp - s * bkq, s * bkp + c * bkq
        values[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
        values[q][q] = s*s*app + 2*s*c*apq + c*c*aqq
        values[p][q] = values[q][p] = 0.0
    else:
        raise ArithmeticError("Jacobi rotations did not converge; rescale the matrix.")
    order = sorted(range(n), key=lambda i: values[i][i])
    return [values[i][i] for i in order], [[row[i] for i in order] for row in basis]


def rotated_ellipsoid(position):
    x, y = position
    return ((x + y) / math.sqrt(2))**2 + 100 * ((x - y) / math.sqrt(2))**2


def run(objective, initial_mean, sigma=1.0, generations=150, seed=7):
    mean = list(initial_mean)
    if (not mean or any(not math.isfinite(x) for x in mean)
            or not math.isfinite(sigma) or sigma <= 0
            or not isinstance(generations, int) or generations < 1):
        raise ValueError("Use a finite mean, positive sigma, and positive integer generations.")

    def evaluate(point):
        cost = float(objective(point))
        if not math.isfinite(cost):
            raise ValueError("The objective must return a finite cost.")
        return cost

    n = len(mean)
    offspring_count = 4 + int(3 * math.log(n))
    parent_count = offspring_count // 2
    raw = [math.log(parent_count + 0.5) - math.log(i + 1) for i in range(parent_count)]
    weights = [x / sum(raw) for x in raw]
    mu_eff = 1 / dot(weights, weights)
    cc = (4 + mu_eff/n) / (n + 4 + 2*mu_eff/n)
    cs = (mu_eff + 2) / (n + mu_eff + 5)
    c1 = 2 / ((n+1.3)**2 + mu_eff)
    cmu = min(1-c1, 2*(mu_eff-2+1/mu_eff) / ((n+2)**2 + mu_eff))
    damping = 1 + 2*max(0, math.sqrt((mu_eff-1)/(n+1))-1) + cs
    chi_n = math.sqrt(n)*(1 - 1/(4*n) + 1/(21*n*n))
    covariance = [[float(i == j) for j in range(n)] for i in range(n)]
    path_sigma, path_c = [0.0]*n, [0.0]*n
    rng = random.Random(seed)
    best_position, best_value = mean[:], evaluate(mean)
    history = [best_value]
    for generation in range(generations):
        eigenvalues, basis = symmetric_eigen(covariance)
        eigenvalues = [max(value, 1e-30) for value in eigenvalues]
        scales = [math.sqrt(value) for value in eigenvalues]
        covariance = [[sum(basis[i][k]*eigenvalues[k]*basis[j][k] for k in range(n))
                       for j in range(n)] for i in range(n)]
        inverse_sqrt = [[sum(basis[i][k]/scales[k]*basis[j][k] for k in range(n))
                         for j in range(n)] for i in range(n)]
        steps, candidates, costs = [], [], []
        for _ in range(offspring_count):
            z = [rng.gauss(0, 1) for _ in range(n)]
            step = matvec(basis, [scale*value for scale, value in zip(scales, z)])
            candidate = [m + sigma*y for m, y in zip(mean, step)]
            steps.append(step)
            candidates.append(candidate)
            costs.append(evaluate(candidate))
        order = sorted(range(offspring_count), key=costs.__getitem__)
        if costs[order[0]] < best_value:
            best_position, best_value = candidates[order[0]][:], costs[order[0]]
        selected = [steps[i] for i in order[:parent_count]]
        weighted = [sum(w*step[j] for w, step in zip(weights, selected)) for j in range(n)]
        mean = [m + sigma*y for m, y in zip(mean, weighted)]
        whitened = matvec(inverse_sqrt, weighted)
        path_sigma = [(1-cs)*p + math.sqrt(cs*(2-cs)*mu_eff)*y
                      for p, y in zip(path_sigma, whitened)]
        norm = math.sqrt(dot(path_sigma, path_sigma))
        corrected = norm / math.sqrt(1-(1-cs)**(2*(generation+1)))
        h = float(corrected / chi_n < 1.4 + 2/(n+1))
        path_c = [(1-cc)*p + h*math.sqrt(cc*(2-cc)*mu_eff)*y
                  for p, y in zip(path_c, weighted)]
        # All covariance terms use steps relative to the old mean and sigma.
        covariance = [[(1-c1-cmu)*covariance[i][j]
                       + c1*(path_c[i]*path_c[j] + (1-h)*cc*(2-cc)*covariance[i][j])
                       + cmu*sum(w*step[i]*step[j] for w, step in zip(weights, selected))
                       for j in range(n)] for i in range(n)]
        sigma *= math.exp((cs/damping)*(norm/chi_n-1))
        if (not math.isfinite(sigma) or sigma <= 0
                or any(not math.isfinite(x) for row in covariance for x in row)):
            raise ArithmeticError("Numerical state failed; rescale the objective inputs.")
        history.append(best_value)
    return {"best_position": best_position, "best_value": best_value, "mean": mean,
            "covariance": covariance, "sigma": sigma, "history": history,
            "evaluations": 1 + offspring_count*generations, "offspring_count": offspring_count}


def main():
    result = run(rotated_ellipsoid, [3, 3])
    print("Full-covariance CMA-ES, implemented with lists and Jacobi rotations")
    for field in ("best_position", "best_value", "covariance", "sigma", "evaluations"):
        print(f"{field}: {result[field]}")


if __name__ == "__main__":
    main()
