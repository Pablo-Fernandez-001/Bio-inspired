"""Synchronous island genetic algorithm with visible ancestry and ring migration.

Each island evolves privately between exchanges. Execution is sequential for a
repeatable teaching trace; logical isolation does not require parallel processes.
Concept reference: https://esa.github.io/pygmo2/archipelago.html
"""

import random


def score(individual):
    return sum(individual["genome"])


def copy_individual(individual):
    return {**individual, "genome": individual["genome"][:]}


def reproduce(population, rng, island, generation):
    """Keep one elite and fill the rest with locally selected offspring."""
    children = [copy_individual(max(population, key=score))]
    events = []

    def tournament():
        return max(rng.sample(population, 3), key=score)

    while len(children) < len(population):
        first, second = tournament(), tournament()
        length = len(first["genome"])
        cut = rng.randrange(1, length)
        genome = first["genome"][:cut] + second["genome"][cut:]
        flipped = []
        for index in range(length):
            if rng.random() < 1/length:
                genome[index] = 1-genome[index]
                flipped.append(index)
        identifier = f"I{island}-G{generation}-N{len(children)}"
        parents = (first["id"], second["id"])
        children.append({"id": identifier, "genome": genome,
                         "birth_island": island, "parents": parents})
        events.append({"generation": generation, "island": island, "id": identifier,
                       "parents": parents, "first": first["genome"][:],
                       "second": second["genome"][:], "cut": cut,
                       "flipped": flipped, "child": genome[:]})
    return children, events


def migrate(islands, count):
    """Copy 1 or 2 best individuals to the next island, replacing its worst."""
    if count not in (1, 2) or len(islands) < 2 or any(len(p) <= count for p in islands):
        raise ValueError("Use at least two islands and 1 or 2 migrants below each population size.")
    # Snapshot ALL outgoing migrants before receiving any: no same-event chain hops.
    outgoing = [[copy_individual(item) for item in sorted(p, key=score, reverse=True)[:count]]
                for p in islands]
    result = [[copy_individual(item) for item in population] for population in islands]
    events = []
    for source, migrants in enumerate(outgoing):
        destination = (source+1) % len(islands)
        worst = sorted(range(len(islands[destination])), key=lambda i: score(islands[destination][i]))[:count]
        replaced = [islands[destination][i]["id"] for i in worst]
        for index, migrant in zip(worst, migrants):
            result[destination][index] = copy_individual(migrant)
        events.append({"source": source, "destination": destination,
                       "migrants": [item["id"] for item in migrants], "replaced": replaced})
    return result, events


def run(island_count=4, population_size=12, genome_length=24, generations=30,
        migration_interval=5, migrants=2, seed=7):
    settings = (island_count, population_size, genome_length, generations, migration_interval, migrants)
    if (not all(isinstance(value, int) for value in settings) or island_count < 2
            or population_size < 3 or genome_length < 2 or generations < 1
            or migration_interval < 1 or migrants not in (1, 2) or migrants >= population_size):
        raise ValueError("Use >=2 islands, >=3 individuals, >=2 bits, positive cycles/interval, and 1 or 2 migrants.")
    # Separate random streams reinforce independence while islands are isolated.
    generators = [random.Random(seed + 1009*i) for i in range(island_count)]
    islands = [[{"id": f"I{i}-G0-N{j}", "genome": [rng.randrange(2) for _ in range(genome_length)],
                 "birth_island": i, "parents": ()} for j in range(population_size)]
               for i, rng in enumerate(generators)]
    best = copy_individual(max((item for population in islands for item in population), key=score))
    history = [score(best)]
    island_history = [[max(map(score, population)) for population in islands]]
    migration_log, reproduction_log = [], []
    for generation in range(1, generations+1):
        for i in range(island_count):
            islands[i], births = reproduce(islands[i], generators[i], i, generation)
            # Keep one illustrative birth per island per generation. Prefer a birth
            # involving an imported parent when one actually occurred, without forcing it.
            example = next((event for event in births if any(
                not parent.startswith(f"I{i}-") for parent in event["parents"])), births[0])
            reproduction_log.append(example)
        if generation % migration_interval == 0:
            islands, exchanges = migrate(islands, migrants)
            migration_log.extend({**event, "generation": generation} for event in exchanges)
        current = max((item for population in islands for item in population), key=score)
        if score(current) > score(best):
            best = copy_individual(current)
        history.append(score(best))
        island_history.append([max(map(score, population)) for population in islands])
    return {"islands": islands, "best": best, "best_score": score(best), "history": history,
            "island_history": island_history, "migration_log": migration_log,
            "reproduction_log": reproduction_log}


def bits(genome):
    return "".join(map(str, genome))


def main():
    result = run()
    print("Island model: four independent OneMax populations, ring exchange every 5 generations")
    print("Two best individuals are COPIED to the next island; population sizes stay fixed.")
    print("\nReproduction examples: before migration (generation 1) and after it (generation 6)")
    for event in result["reproduction_log"]:
        if event["generation"] not in (1, 6):
            continue
        cut = event["cut"]
        print(f"\nG{event['generation']} island {event['island']}: {event['parents']} -> {event['id']}")
        print("Parent A:", bits(event["first"][:cut]) + "|" + bits(event["first"][cut:]))
        print("Parent B:", bits(event["second"][:cut]) + "|" + bits(event["second"][cut:]))
        print("Child:   ", bits(event["child"]), "flipped zero-based positions:", event["flipped"])
    print("\nMigration events (all donors selected before any incoming replacement):")
    for event in result["migration_log"]:
        print(f"G{event['generation']:2}: I{event['source']} -> I{event['destination']}: "
              f"{event['migrants']} replace {event['replaced']}")
    print("\nGeneration | Best score on each island, measured after any migration")
    for generation in range(0, len(result["island_history"]), 5):
        print(f"{generation:10} | {result['island_history'][generation]}")
    print("Best genome:", bits(result["best"]["genome"]), "score:", result["best_score"], "/ 24")


if __name__ == "__main__":
    main()
