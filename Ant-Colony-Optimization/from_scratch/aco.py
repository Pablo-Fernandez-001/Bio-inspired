# Independent teaching version; standard library only. See README.md.
"""Shared course ACO: explicit continuations, pheromone/distance choice, and 1/L deposits.

The two examples differ only in their graph data and destination. This engine
supports their acyclic edge-continuation graphs, including revisited node labels.
"""

import math
import random


def prepare_graph(records, start, destination):
    """Copy and validate four-field records before any pheromone is modified."""
    if (not isinstance(start, str) or not isinstance(destination, str)
            or len(start) != 1 or len(destination) != 1 or start == destination):
        raise ValueError("Use distinct single-character start and destination labels.")
    graph = {}
    for record in records:
        if not isinstance(record, (tuple, list)) or len(record) != 4:
            raise ValueError("Each edge needs name, continuations, distance, and pheromone.")
        name, following, distance, pheromone = record
        if not isinstance(name, str) or len(name) != 2 or name in graph:
            raise ValueError("Edge names must be unique two-character endpoint pairs.")
        if (not isinstance(following, (tuple, list))
                or any(not isinstance(item, str) for item in following)
                or len(set(following)) != len(following)):
            raise ValueError(f"Invalid or duplicate continuations for {name}.")
        distance, pheromone = float(distance), float(pheromone)
        if (not math.isfinite(distance) or distance <= 0
                or not math.isfinite(pheromone) or pheromone <= 0):
            raise ValueError("Distances and initial pheromones must be finite and positive.")
        graph[name] = {"next": tuple(following), "distance": distance, "pheromone": pheromone}
    if not graph:
        raise ValueError("A nonempty graph is required.")
    for name, edge in graph.items():
        if (name[-1] == destination) != (not edge["next"]):
            raise ValueError("Only arrival at the destination may end a route.")
        for following in edge["next"]:
            if following not in graph or name[-1] != following[0]:
                raise ValueError(f"Invalid continuation {name} -> {following}.")

    visiting, visited = set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError("Edge-continuation cycles are not supported by these examples.")
        if name in visited:
            return
        visiting.add(name)
        for following in graph[name]["next"]:
            visit(following)
        visiting.remove(name)
        visited.add(name)

    for name in graph:
        visit(name)
    # A canonical starting order makes results independent of record storage order.
    starters = tuple(sorted(name for name in graph if name[0] == start))
    if not starters:
        raise ValueError("No edges leave the start node.")
    return graph, starters


def selection_probabilities(choices, graph):
    if not choices or any(name not in graph for name in choices):
        raise ValueError("Choose from a nonempty collection of known edges.")
    if any(not math.isfinite(graph[name]["pheromone"]) or graph[name]["pheromone"] <= 0
           for name in choices):
        raise ArithmeticError("Pheromone vanished or overflowed; reduce the run or rescale the problem.")
    # log(tau/distance) with a common shift preserves ratios without overflowing tau/distance.
    logs = [math.log(graph[name]["pheromone"]) - math.log(graph[name]["distance"])
            for name in choices]
    largest = max(logs)
    weights = [math.exp(value - largest) for value in logs]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def choose_edge(choices, graph, rng=random):
    probabilities = selection_probabilities(choices, graph)
    draw, cumulative = rng.random(), 0.0
    for name, probability in zip(choices, probabilities):
        cumulative += probability
        if draw < cumulative:
            return name
    return choices[-1]  # Floating-point sums can finish just below one.


def ant(graph, starters, destination, rng=random):
    """Follow the chosen edge's continuations until the actual destination."""
    path, choices = [], starters
    while choices:
        name = choose_edge(choices, graph, rng)
        path.append(name)
        if name[-1] == destination:
            return path
        choices = graph[name]["next"]
    raise ValueError("The route ended before reaching its destination.")


def path_length(path, graph, start, destination):
    if not path:
        raise ValueError("A complete, nonempty route is required.")
    node, previous = start, None
    for name in path:
        if name not in graph or name[0] != node:
            raise ValueError(f"Unknown or disconnected route edge: {name}.")
        if previous is not None and name not in graph[previous]["next"]:
            raise ValueError(f"Continuation {previous} -> {name} is not permitted.")
        node, previous = name[-1], name
    if node != destination:
        raise ValueError("The route does not reach the requested destination.")
    distance = math.fsum(graph[name]["distance"] for name in path)
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("A route needs a finite, positive total distance.")
    return distance


def evaporate(graph, rate):
    if not math.isfinite(rate) or not 0 <= rate < 1:
        raise ValueError("Evaporation must be finite and in [0, 1).")
    values = {name: edge["pheromone"] * (1 - rate) for name, edge in graph.items()}
    if any(not math.isfinite(value) or value <= 0 for value in values.values()):
        raise ArithmeticError("Evaporation produced an invalid pheromone level.")
    for name, value in values.items():
        graph[name]["pheromone"] = value


def update_pheromone(paths, graph, start, destination):
    """Validate all routes, score each once, then apply their 1/length deposits."""
    costs = [path_length(path, graph, start, destination) for path in paths]
    values = {name: edge["pheromone"] for name, edge in graph.items()}
    for path, cost in zip(paths, costs):
        deposit = 1 / cost
        for name in path:
            values[name] += deposit
    if any(not math.isfinite(value) or value <= 0 for value in values.values()):
        raise ArithmeticError("Pheromone deposits overflowed; rescale route distances.")
    for name, value in values.items():
        graph[name]["pheromone"] = value
    return costs


def run(records, start="A", destination="D", ants=5, iterations=10, evaporation=0.3, seed=7):
    if (not isinstance(ants, int) or ants < 1
            or not isinstance(iterations, int) or iterations < 1
            or not math.isfinite(evaporation) or not 0 <= evaporation < 1):
        raise ValueError("Use positive integer counts and finite evaporation in [0, 1).")
    graph, starters = prepare_graph(records, start, destination)
    rng = random.Random(seed)
    best_path, best_length, history = [], math.inf, []
    for _ in range(iterations):
        # Preserve the course order: evaporation, frozen-colony construction, then deposits.
        evaporate(graph, evaporation)
        paths = [ant(graph, starters, destination, rng) for _ in range(ants)]
        costs = update_pheromone(paths, graph, start, destination)
        best_index = min(range(ants), key=costs.__getitem__)
        if costs[best_index] < best_length:
            best_path, best_length = paths[best_index][:], costs[best_index]
        history.append(best_length)
    return {"best_path": best_path, "best_length": best_length, "history": history,
            "last_paths": paths, "last_lengths": costs,
            "pheromones": {name: edge["pheromone"] for name, edge in graph.items()},
            "routes_evaluated": ants * iterations}


def print_results(result, start):
    nodes = [start] + [name[-1] for name in result["best_path"]]
    print("Best route:", " -> ".join(nodes))
    print("Edge sequence:", result["best_path"])
    print(f"Total distance: {result['best_length']:g}")
    print(f"Completed routes evaluated: {result['routes_evaluated']}")
    print("Best distance by iteration:", result["history"])
    print("Final pheromone levels:")
    for name, value in sorted(result["pheromones"].items()):
        print(f"  {name}: {value:.6f}")
    print("Last colony:")
    for path, distance in zip(result["last_paths"], result["last_lengths"]):
        print(f"  {path}: distance {distance:g}")
