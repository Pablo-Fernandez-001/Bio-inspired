"""Feedforward NEAT teaching implementation, using only Python's standard library.

CASE STUDY: evolve XOR from two inputs and one sigmoid output, initially without
hidden nodes. Historical innovations align crossover; species protect different
structures. No backpropagation or prebuilt XOR topology is used.
"""

import math
import random


XOR_CASES = (((0.0, 0.0), 0), ((0.0, 1.0), 1),
             ((1.0, 0.0), 1), ((1.0, 1.0), 0))
INPUTS, OUTPUT = (-1, -2), 0


class Innovations:
    """Give the same structural event the same identifiers in different genomes."""
    def __init__(self):
        self.connections, self.splits = {}, {}
        self.next_node = 1

    def connection(self, source, target):
        key = (source, target)
        if key not in self.connections:
            self.connections[key] = len(self.connections)
        return self.connections[key]

    def split(self, innovation, source, target):
        if innovation not in self.splits:
            node = self.next_node
            self.next_node += 1
            self.splits[innovation] = (node, self.connection(source, node),
                                      self.connection(node, target))
        return self.splits[innovation]


def edge(source, target, weight):
    return {"source": source, "target": target, "weight": weight, "enabled": True}


def new_genome(tracker, rng):
    return {"biases": {OUTPUT: rng.gauss(0, 1)},
            "connections": {tracker.connection(source, OUTPUT): edge(source, OUTPUT, rng.gauss(0, 1))
                            for source in INPUTS}, "fitness": None}


def copy_genome(genome):
    return {"biases": genome["biases"].copy(),
            "connections": {key: gene.copy() for key, gene in genome["connections"].items()},
            "fitness": genome["fitness"]}


def network_order(genome):
    known = set(INPUTS)
    pending, order = set(genome["biases"]), []
    incoming = {node: [] for node in pending}
    for gene in genome["connections"].values():
        if gene["enabled"]:
            if gene["source"] not in known | pending or gene["target"] not in pending:
                raise ValueError("Connection endpoints must refer to existing nodes.")
            incoming[gene["target"]].append(gene)
    while pending:
        ready = sorted(node for node in pending if all(g["source"] in known for g in incoming[node]))
        if not ready:
            raise ValueError("A feedforward network cannot contain an enabled cycle.")
        for node in ready:
            order.append((node, incoming[node]))
            known.add(node)
            pending.remove(node)
    return order


def activate(genome, inputs, order=None):
    if len(inputs) != 2 or any(not math.isfinite(x) for x in inputs):
        raise ValueError("XOR expects two finite input values.")
    values = dict(zip(INPUTS, inputs))
    for node, incoming in network_order(genome) if order is None else order:
        z = genome["biases"][node] + sum(g["weight"]*values[g["source"]] for g in incoming)
        values[node] = 1 / (1 + math.exp(-max(-60, min(60, 5*z))))
    return values[OUTPUT]


def score(genome):
    order = network_order(genome)
    return 4 - sum((activate(genome, inputs, order) - expected)**2 for inputs, expected in XOR_CASES)


def would_cycle(genome, source, target):
    # Include disabled genes so later re-enabling or crossover cannot close a cycle.
    pending, visited = [target], set()
    while pending:
        node = pending.pop()
        if node == source:
            return True
        if node not in visited:
            visited.add(node)
            pending.extend(g["target"] for g in genome["connections"].values() if g["source"] == node)
    return False


def split_connection(genome, innovation, tracker):
    original = genome["connections"][innovation]
    if not original["enabled"]:
        return False
    node, first, second = tracker.split(innovation, original["source"], original["target"])
    if node in genome["biases"]:
        return False
    original["enabled"] = False
    genome["biases"][node] = 0.0
    genome["connections"][first] = edge(original["source"], node, 1.0)
    genome["connections"][second] = edge(node, original["target"], original["weight"])
    return True


def add_connection(genome, tracker, rng):
    sources = list(INPUTS) + sorted(node for node in genome["biases"] if node != OUTPUT)
    targets = sorted(genome["biases"])
    existing = {(g["source"], g["target"]): g for g in genome["connections"].values()}
    choices = [(a, b) for a in sources for b in targets if a != b
               and ((a, b) not in existing or not existing[a, b]["enabled"])
               and not would_cycle(genome, a, b)]
    if not choices:
        return False
    source, target = rng.choice(choices)
    key = tracker.connection(source, target)
    if key in genome["connections"]:
        genome["connections"][key]["enabled"] = True
    else:
        genome["connections"][key] = edge(source, target, rng.gauss(0, 1))
    return True


def mutate(genome, tracker, rng):
    for gene in genome["connections"].values():
        draw = rng.random()
        if draw < 0.8:
            gene["weight"] = max(-30, min(30, gene["weight"] + rng.gauss(0, 0.5)))
        elif draw < 0.9:
            gene["weight"] = max(-30, min(30, rng.gauss(0, 1)))
        if rng.random() < 0.01:
            gene["enabled"] = not gene["enabled"]
    for node, bias in genome["biases"].items():
        draw = rng.random()
        if draw < 0.7:
            genome["biases"][node] = max(-30, min(30, bias + rng.gauss(0, 0.5)))
        elif draw < 0.8:
            genome["biases"][node] = max(-30, min(30, rng.gauss(0, 1)))
    enabled = [key for key, gene in genome["connections"].items() if gene["enabled"]]
    if enabled and rng.random() < 0.08:
        split_connection(genome, rng.choice(enabled), tracker)
    if rng.random() < 0.25:
        add_connection(genome, tracker, rng)
    genome["fitness"] = None


def compatibility(first, second):
    a, b = first["connections"], second["connections"]
    matching = a.keys() & b.keys()
    unmatched = a.keys() ^ b.keys()
    maximum_a, maximum_b = max(a, default=-1), max(b, default=-1)
    excess = sum(key > min(maximum_a, maximum_b) for key in unmatched)
    disjoint = len(unmatched) - excess
    normalizer = max(len(a), len(b))
    if normalizer < 20:
        normalizer = 1
    weight_difference = sum(abs(a[k]["weight"] - b[k]["weight"]) for k in matching) / max(1, len(matching))
    return (excess + disjoint) / normalizer + 0.4*weight_difference


def crossover(first, second, rng):
    if first["fitness"] < second["fitness"] or (first["fitness"] == second["fitness"] and rng.random() < 0.5):
        first, second = second, first
    child = copy_genome(first)
    for key, gene in child["connections"].items():
        if key in second["connections"]:
            other = second["connections"][key]
            if rng.random() < 0.5:
                child["connections"][key] = other.copy()
            if not gene["enabled"] or not other["enabled"]:
                child["connections"][key]["enabled"] = rng.random() >= 0.75
    for node in child["biases"]:
        if node in second["biases"] and rng.random() < 0.5:
            child["biases"][node] = second["biases"][node]
    child["fitness"] = None
    return child


def speciate(population, threshold=3.0):
    species = []
    for genome in population:
        for group in species:
            if compatibility(genome, group[0]) < threshold:
                group.append(genome)
                break
        else:
            species.append([genome])
    return species


def run(population_size=150, generations=300, seed=7):
    if (not isinstance(population_size, int) or population_size < 2
            or not isinstance(generations, int) or generations < 1):
        raise ValueError("Use an integer population >= 2 and positive integer generations.")
    tracker, rng = Innovations(), random.Random(seed)
    population = [new_genome(tracker, rng) for _ in range(population_size)]
    best, history, species_history = None, [], []
    for generation in range(generations):
        for genome in population:
            genome["fitness"] = score(genome)
        current = max(population, key=lambda g: g["fitness"])
        if best is None or current["fitness"] > best["fitness"]:
            best = copy_genome(current)
        groups = speciate(population)
        history.append(best["fitness"])
        species_history.append(len(groups))
        if best["fitness"] >= 3.9 or generation == generations - 1:
            break
        for group in groups:
            group.sort(key=lambda g: g["fitness"], reverse=True)
        # One champion per species protects developing structures, with no global injection.
        following = [copy_genome(group[0]) for group in groups]
        # Summing individual F / species_size yields mean fitness as the species share.
        shares = [sum(g["fitness"] for g in group) / len(group) for group in groups]
        if not any(shares):
            shares = [1.0] * len(groups)  # No fitness preference exists in an all-zero population.
        pools = [group[:max(2, math.ceil(0.2*len(group)))] for group in groups]
        while len(following) < population_size:
            draw, cumulative = rng.random()*sum(shares), 0.0
            chosen = len(groups) - 1
            for index, share in enumerate(shares):
                cumulative += share
                if draw < cumulative:
                    chosen = index
                    break
            parents = pools[chosen]
            first, second = rng.choice(parents), rng.choice(parents)
            child = crossover(first, second, rng)
            mutate(child, tracker, rng)
            following.append(child)
        population = following
    return {"genome": best, "best_fitness": best["fitness"], "history": history,
            "species_history": species_history, "evaluations": population_size*len(history)}


def main():
    result = run()
    genome = result["genome"]
    print("NEAT from scratch: XOR, no backpropagation or supplied hidden topology")
    print("Best fitness:", result["best_fitness"], "/ 4; target reached:", result["best_fitness"] >= 3.9)
    print("Evaluations:", result["evaluations"], "; final species:", result["species_history"][-1])
    print("Stored hidden nodes:", len(genome["biases"]) - 1)
    for inputs, expected in XOR_CASES:
        output = activate(genome, inputs)
        print(f"{inputs}: {output:.6f} -> {int(output >= 0.5)} (expected {expected})")


if __name__ == "__main__":
    main()
