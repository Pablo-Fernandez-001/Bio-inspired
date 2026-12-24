"""Tree genetic programming for symbolic regression, without eval or a GP library.

Individuals are immutable tuples representing expressions, not Python source code.
Reference: https://digitalcommons.morris.umn.edu/cs_facpubs/1/
"""

import random


TRAIN = [(i/2, (i/2)**2 + i/2 + 1) for i in range(-4, 5)]
TEST = [(x, x*x+x+1) for x in (-2.5, -1.75, -0.75, 0.25, 1.25, 2.5)]
OPERATORS = ("add", "sub", "mul", "div")


def evaluate(tree, x):
    if tree[0] == "x":
        return x
    if tree[0] == "const":
        return tree[1]
    left, right = evaluate(tree[1], x), evaluate(tree[2], x)
    if tree[0] == "add":
        value = left + right
    elif tree[0] == "sub":
        value = left - right
    elif tree[0] == "mul":
        value = left * right
    elif tree[0] == "div":
        # Protected division keeps randomly generated expressions evaluable.
        value = left/right if abs(right) > 1e-8 else 1.0
    else:
        raise ValueError("Unknown tree operator.")
    return max(-1e6, min(1e6, value))


def node_count(tree):
    return 1 if tree[0] in ("x", "const") else 1 + node_count(tree[1]) + node_count(tree[2])


def depth(tree):
    # A terminal has depth zero; count operator edges along the longest path.
    return 0 if tree[0] in ("x", "const") else 1 + max(depth(tree[1]), depth(tree[2]))


def paths(tree):
    # Empty path selects the root; 1 and 2 select left and right child tuples.
    result = [()]
    if tree[0] in OPERATORS:
        for branch in (1, 2):
            result.extend((branch,) + path for path in paths(tree[branch]))
    return result


def subtree(tree, path):
    return tree if not path else subtree(tree[path[0]], path[1:])


def replace(tree, path, replacement):
    if not path:
        return replacement
    branch = path[0]
    children = [tree[1], tree[2]]
    children[branch-1] = replace(tree[branch], path[1:], replacement)
    return (tree[0], *children)


def random_tree(rng, max_depth):
    if max_depth == 0 or rng.random() < 0.25:
        return ("x",) if rng.random() < 0.5 else ("const", float(rng.choice([-2, -1, 0, 1, 2])))
    return (rng.choice(OPERATORS), random_tree(rng, max_depth-1), random_tree(rng, max_depth-1))


def crossover(first, second, rng, max_depth):
    location = rng.choice(paths(first))
    donor = subtree(second, rng.choice(paths(second)))
    child = replace(first, location, donor)
    # Reject overgrown offspring instead of silently increasing the depth budget.
    return child if depth(child) <= max_depth else first


def mutate(tree, rng, max_depth):
    location = rng.choice(paths(tree))
    # Remaining depth is measured from the selected location to the allowed bottom.
    return replace(tree, location, random_tree(rng, max_depth-len(location)))


def mse(tree, data):
    return sum((evaluate(tree, x)-target)**2 for x, target in data) / len(data)


def format_tree(tree):
    if tree[0] == "x":
        return "x"
    if tree[0] == "const":
        return f"{tree[1]:g}"
    left, right = format_tree(tree[1]), format_tree(tree[2])
    if tree[0] == "div":
        return f"pdiv({left}, {right})"
    symbol = {"add": "+", "sub": "-", "mul": "*"}[tree[0]]
    return f"({left} {symbol} {right})"


def run(population_size=100, generations=80, max_depth=5, seed=7):
    if (not all(isinstance(value, int) for value in (population_size, generations, max_depth))
            or population_size < 3 or generations < 1 or max_depth < 1):
        raise ValueError("Use integer population >= 3, generations >= 1, and depth >= 1.")
    rng = random.Random(seed)
    population = [random_tree(rng, min(3, max_depth)) for _ in range(population_size)]
    history = []
    for generation in range(generations+1):
        # A small node penalty limits bloat. Selection sees TRAIN only, never TEST.
        errors = [mse(tree, TRAIN) for tree in population]
        scores = [error + 0.001*node_count(tree) for error, tree in zip(errors, population)]
        order = sorted(range(population_size), key=lambda i: scores[i])
        history.append(scores[order[0]])
        if generation == generations:
            break
        children = [population[i] for i in order[:2]]

        def tournament():
            return population[min(rng.sample(range(population_size), 3), key=lambda i: scores[i])]

        while len(children) < population_size:
            parent = tournament()
            child = crossover(parent, tournament(), rng, max_depth) if rng.random() < 0.8 else parent
            if rng.random() < 0.25:
                child = mutate(child, rng, max_depth)
            children.append(child)
        population = children
    best = population[order[0]]
    return {"tree": best, "expression": format_tree(best), "train_mse": errors[order[0]],
            "test_mse": mse(best, TEST), "nodes": node_count(best), "history": history,
            "evaluations": population_size*(generations+1)}


def main():
    result = run()
    print("Genetic programming: discover an expression from (x,y) observations")
    print("Reference data rule: x*x+x+1 (not supplied to the tree generator)")
    for generation in range(0, len(result["history"]), 20):
        print(f"Generation {generation:3}: penalized score {result['history'][generation]:.6e}")
    print("Expression:", result["expression"])
    print("Nodes:", result["nodes"])
    print("Training MSE:", result["train_mse"], "held-out MSE:", result["test_mse"])
    print("pdiv means protected division; operator outputs are clipped to +/-1e6.")


if __name__ == "__main__":
    main()
