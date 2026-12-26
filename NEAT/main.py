"""Evolve a neural network for XOR using NEAT-Python 2.0.0.

NEAT changes weights AND structure; no backpropagation is used in this example.
See README.md for equations, configuration, and practical applications.
API reference: https://neat-python.readthedocs.io/en/latest/xor_example.html
"""

# CASE STUDY: EVOLVE A NEURAL NETWORK THAT SOLVES XOR
#
# PROBLEM AND INPUTS
# XOR outputs 1 when exactly one of its two Boolean inputs is 1:
#     Inputs     Expected
#     (0, 0)        0
#     (0, 1)        1
#     (1, 0)        1
#     (1, 1)        0
# Every genome is evaluated on all four cases.
#
# DEFAULT EVOLUTION PARAMETERS
# Population: 150; at most 300 generations; random seed: 7.
# Stop when best fitness reaches 3.9, or when the generation budget is spent.
# Start with two input pins, one sigmoid output, and no hidden nodes.
# config-feedforward.ini controls mutation, crossover, and species formation.
#
# CANDIDATE FORMAT
# A genome stores node genes and connection genes, including weights, biases,
# and enabled flags; it can grow hidden structure during evolution.
# Build its feedforward network, then network.activate((0.0, 1.0)) returns
# a one-element output list such as [0.9]. Threshold at 0.5 for a digit 0 or 1.
#
# OBJECTIVE AND EXPECTED RESULT
# Maximize fitness = 4 - sum_of_squared_output_errors over the four cases.
# Constant output 0.5 scores 3.0; outputs [0.1, 0.9, 0.9, 0.1] score 3.96.
# Output includes the winning genome, its topology summary, and four predictions.
# This evolves both topology and weights; it uses no backpropagation.
# All possible Boolean cases are used for fitness, with no held-out split.

from pathlib import Path

import neat


# XOR is 1 when exactly one input is 1; it needs a nonlinear solution.
# Every genome sees the same four cases, making fitness comparisons fair.
XOR_CASES = (((0.0, 0.0), 0), ((0.0, 1.0), 1),
             ((1.0, 0.0), 1), ((1.0, 1.0), 0))


def score_network(network):
    """Return 4 minus total squared error; larger fitness is better."""
    error = 0.0
    for inputs, expected in XOR_CASES:
        # activate returns a list because networks can have multiple outputs.
        predicted = network.activate(inputs)[0]
        # Squaring penalizes large errors and prevents opposite errors canceling.
        error += (expected - predicted) ** 2
    return 4.0 - error


def evaluate_genomes(genomes, config):
    """NEAT calls this callback to evaluate every genome in a generation."""
    for _, genome in genomes:
        # A genome stores genes; create builds the network that executes them.
        network = neat.nn.FeedForwardNetwork.create(genome, config)
        # NEAT uses this field to choose parents and decide when to stop.
        genome.fitness = score_network(network)


def run(generations=300, seed=7, verbose=True):
    """Return the best genome found and the configuration used to interpret it."""
    if generations < 1:
        raise ValueError("At least one generation is required.")
    # Resolve beside this file so the command works from any working directory.
    config_path = Path(__file__).with_name("config-feedforward.ini")
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         str(config_path))
    # The library manages speciation, crossover, innovation tracking, and mutation.
    # A fixed seed makes this experiment repeatable in the same environment.
    population = neat.Population(config, seed=seed)
    if verbose:
        population.add_reporter(neat.StdOutReporter(False))
    # Stop on fitness >= 3.9 or after the generation budget, whichever comes first.
    winner = population.run(evaluate_genomes, generations)
    return winner, config


def main():
    winner, config = run()
    network = neat.nn.FeedForwardNetwork.create(winner, config)
    hidden = sum(key not in config.genome_config.output_keys for key in winner.nodes)
    enabled = sum(connection.enabled for connection in winner.connections.values())
    print(f"\nBest fitness: {winner.fitness:.6f} / 4.0")
    print(f"Stored hidden nodes: {hidden}; enabled connections: {enabled}")
    # A budget-limited run can return a useful genome without meeting the target.
    print(f"Fitness target reached: {winner.fitness >= config.fitness_threshold}")
    print("\nInput -> raw output -> class (expected)")
    correct = 0
    for inputs, expected in XOR_CASES:
        output = network.activate(inputs)[0]
        # The threshold is only for display; fitness uses the continuous output.
        predicted = int(output >= 0.5)
        correct += predicted == expected
        print(f"{inputs} -> {output:.6f} -> {predicted} ({expected})")
    print(f"Correct XOR cases: {correct}/{len(XOR_CASES)}")
    # Stored genes can include disabled edges or nodes unused by the final output.
    print("\nWinning genome (node and connection genes):")
    print(winner)


if __name__ == "__main__":
    main()
