# Independent teaching version; standard library only. See README.md.
"""A competitive evolutionary 'colosseum': direct strategy duels and reproduction.

The name is an educational metaphor, not a standardized optimizer. A league
evaluates fighters against peers; a final knockout illustrates bracket effects.
No third-party dependencies. See README.md for the equations and limitations.
"""

# CASE STUDY: EVOLVE STRATEGIES BY COMPETING AGAINST EACH OTHER
#
# PROBLEM AND INPUTS
# Fighters choose Rock, Paper, or Scissors using an inherited mixed policy.
# An encounter uses expected utility, not one randomly sampled hand.
# Payoff to the row strategy is:
#                     Opponent
#                  Rock  Paper  Scissors
#     Rock           0    -1       1
#     Paper          1     0      -1
#     Scissors      -1     1       0
#
# DEFAULT EVOLUTION PARAMETERS
# Twelve fighters; twenty reproductive generations; twelve tokens per genome.
# League points: win=3, draw=1, loss=0; keep two elites; mutation chance: 0.4.
# Parents come from the league's top half; random seed: 7.
# A separate final knockout illustrates pairing and tie-lottery effects.
#
# CANDIDATE FORMAT
#     {"id": "G0-N0", "genome": [6, 3, 3], "parents": ()}
# Counts are [Rock, Paper, Scissors], so this fighter's probabilities are
# [0.5, 0.25, 0.25]. Children sample twelve tokens from averaged parental policies.
# A mutation transfers one token between actions, keeping the total unchanged.
#
# OBJECTIVE AND EXPECTED RESULT
# Reproduction favors league points, then summed expected utility.
# Output includes standings, duels, reproduction traces, and the final bracket.
# Exploitability independently measures worst-opponent vulnerability; it does
# not choose parents. Uniform [4,4,4] is unexploitable in this game, yet league
# points need not favor it. A champion is relative to its opponents and rules.
# "Colosseum" is this example's teaching name, not a standardized optimizer.

import random


# Rows and columns are Rock, Paper, Scissors. A win is +1; a loss is -1.
PAYOFF = ((0, -1, 1), (1, 0, -1), (-1, 1, 0))
EPSILON = 1e-12


def policy(genome):
    """Turn three nonnegative integer token counts into action probabilities."""
    if (len(genome) != 3 or any(not isinstance(value, int) or value < 0 for value in genome)
            or sum(genome) == 0):
        raise ValueError("Use three nonnegative integer counts with a positive total.")
    total = sum(genome)
    return [value/total for value in genome]


def duel(first, second):
    """Expected payoff to the first strategy; no sampled single-hand luck."""
    a, b = policy(first), policy(second)
    return sum(a[i]*PAYOFF[i][j]*b[j] for i in range(3) for j in range(3))


def exploitability(genome):
    # A mixture's worst opponent can be found among the three pure actions here.
    # This is an external diagnostic, never an input to parent selection.
    return max(0.0, -min(duel(genome, pure) for pure in ([1, 0, 0], [0, 1, 0], [0, 0, 1])))


def copy_fighter(fighter):
    return {**fighter, "genome": fighter["genome"][:]}


def league(population):
    """Each unordered pair fights once; rank by points, payoff sum, then ID."""
    if len(population) < 2 or len({item["id"] for item in population}) != len(population):
        raise ValueError("A league needs at least two fighters with distinct IDs.")
    standings = [{"fighter": copy_fighter(item), "points": 0, "utility": 0.0,
                  "wins": 0, "draws": 0, "losses": 0} for item in population]
    matches = []
    for i in range(len(population)):
        for j in range(i+1, len(population)):
            first, second = standings[i], standings[j]
            utility = duel(first["fighter"]["genome"], second["fighter"]["genome"])
            first["utility"] += utility
            second["utility"] -= utility
            if abs(utility) <= EPSILON:
                for row in (first, second):
                    row["draws"] += 1
                    row["points"] += 1
                winner = None
            else:
                winning, losing = (first, second) if utility > 0 else (second, first)
                winning["wins"] += 1
                winning["points"] += 3
                losing["losses"] += 1
                winner = winning["fighter"]["id"]
            matches.append({"first": first["fighter"]["id"], "second": second["fighter"]["id"],
                            "payoff": utility, "winner": winner})
    standings.sort(key=lambda row: (-row["points"], -row["utility"], row["fighter"]["id"]))
    return standings, matches


def breed(first, second, identifier, rng):
    total = sum(first["genome"])
    policy(first["genome"])
    policy(second["genome"])
    if total != sum(second["genome"]):
        raise ValueError("Parents must have the same token budget.")
    # Token-wise recombination samples from the average parental action distribution.
    weights = [a+b for a, b in zip(first["genome"], second["genome"])]
    genome = [0, 0, 0]
    for action in rng.choices(range(3), weights=weights, k=total):
        genome[action] += 1
    before = genome[:]
    transfer = None
    if rng.random() < 0.4:
        source = rng.choice([i for i, count in enumerate(genome) if count > 0])
        destination = rng.choice([i for i in range(3) if i != source])
        genome[source] -= 1
        genome[destination] += 1
        transfer = (source, destination)
    parents = (first["id"], second["id"])
    child = {"id": identifier, "genome": genome, "parents": parents}
    return child, {"child": identifier, "parents": parents, "before_mutation": before,
                   "transfer": transfer, "genome": genome[:]}


def knockout(population, rng):
    """Single-elimination illustration: expected draws are settled by a logged lottery."""
    if len(population) < 2 or len({item["id"] for item in population}) != len(population):
        raise ValueError("Use at least two fighters with distinct IDs.")
    contestants = [copy_fighter(item) for item in population]
    rng.shuffle(contestants)
    events, round_number = [], 1
    while len(contestants) > 1:
        survivors = []
        for i in range(0, len(contestants), 2):
            first = contestants[i]
            if i+1 == len(contestants):
                survivors.append(first)
                events.append({"round": round_number, "first": first["id"], "second": None,
                               "payoff": None, "winner": first["id"], "bye": True, "tie_break": False})
                continue
            second = contestants[i+1]
            utility = duel(first["genome"], second["genome"])
            tied = abs(utility) <= EPSILON
            winner = rng.choice((first, second)) if tied else (first if utility > 0 else second)
            survivors.append(winner)
            events.append({"round": round_number, "first": first["id"], "second": second["id"],
                           "payoff": utility, "winner": winner["id"], "bye": False, "tie_break": tied})
        contestants = survivors
        round_number += 1
    return copy_fighter(contestants[0]), events


def run(population_size=12, generations=20, tokens=12, seed=7):
    if (not all(isinstance(value, int) for value in (population_size, generations, tokens))
            or population_size < 3 or generations < 1 or tokens < 1):
        raise ValueError("Use integer population >= 3, generations >= 1, and tokens >= 1.")
    rng = random.Random(seed)
    genomes = [[tokens, 0, 0], [0, tokens, 0], [0, 0, tokens]]
    while len(genomes) < population_size:
        actions = rng.choices(range(3), k=tokens)
        genomes.append([actions.count(action) for action in range(3)])
    population = [{"id": f"G0-N{i}", "genome": genome, "parents": ()} for i, genome in enumerate(genomes)]
    archive = copy_fighter(min(population, key=lambda item: exploitability(item["genome"])))
    archive_history, league_history, births = [], [], []
    initial_matches = []
    for generation in range(generations+1):
        standings, matches = league(population)
        if generation == 0:
            initial_matches = matches
        for item in population:
            if exploitability(item["genome"]) < exploitability(archive["genome"]):
                archive = copy_fighter(item)
        archive_history.append(exploitability(archive["genome"]))
        champion = standings[0]["fighter"]
        league_history.append({"generation": generation, "champion": champion["id"],
                               "points": standings[0]["points"],
                               "exploitability": exploitability(champion["genome"])})
        if generation == generations:
            break
        # League success alone governs reproduction; the diagnostic archive is not consulted.
        children = [copy_fighter(row["fighter"]) for row in standings[:2]]
        parent_pool = [row["fighter"] for row in standings[:max(2, population_size//2)]]
        while len(children) < population_size:
            child, event = breed(rng.choice(parent_pool), rng.choice(parent_pool),
                                 f"G{generation+1}-N{len(children)}", rng)
            if len(children) == 2:
                births.append({**event, "generation": generation+1})
            children.append(child)
        population = children
    # Independent reporting RNG: changing the bracket does not change evolution.
    bracket_champion, bracket = knockout(population, random.Random(seed+99991))
    return {"population": population, "standings": standings, "champion": copy_fighter(champion),
            "initial_matches": initial_matches, "final_matches": matches, "births": births,
            "league_history": league_history, "least_exploitable": archive,
            "archive_history": archive_history, "bracket_champion": bracket_champion,
            "bracket": bracket, "league_matches": (generations+1)*population_size*(population_size-1)//2}


def main():
    result = run()
    print("Evolutionary colosseum: Rock/Paper/Scissors policy counts, 12 tokens per fighter")
    print("Expected-payoff league: win = 3 points, draw = 1, loss = 0")
    print("\nFirst encounters (positive payoff favors the first fighter):")
    for event in result["initial_matches"][:6]:
        print(f"{event['first']} vs {event['second']}: {event['payoff']:+.3f}; winner {event['winner'] or 'draw'}")
    print("\nReproduction examples (action indices: 0=Rock, 1=Paper, 2=Scissors):")
    for event in result["births"][:4]:
        print(f"{event['parents']} -> {event['child']}: {event['before_mutation']} "
              f"transfer {event['transfer']} -> {event['genome']}")
    print("\nFinal league standings: ID, genome, points, wins/draws/losses, exploitability")
    for row in result["standings"]:
        item = row["fighter"]
        print(item["id"], item["genome"], row["points"],
              f"{row['wins']}/{row['draws']}/{row['losses']}", f"{exploitability(item['genome']):.3f}")
    print("\nFinal knockout bracket:")
    for event in result["bracket"]:
        suffix = "bye" if event["bye"] else ("draw lottery" if event["tie_break"] else f"payoff {event['payoff']:+.3f}")
        print(f"Round {event['round']}: {event['first']} vs {event['second']} -> {event['winner']} ({suffix})")
    print("League champion:", result["champion"])
    print("Knockout champion:", result["bracket_champion"])
    print("Least exploitable observed (diagnostic only):", result["least_exploitable"])
    print("Final best observed exploitability:", result["archive_history"][-1])
    print("League matches:", result["league_matches"], "; played knockout matches:", sum(not e["bye"] for e in result["bracket"]))
    print("A champion is relative to the opponents and competition rules, not universally strongest.")


if __name__ == "__main__":
    main()
