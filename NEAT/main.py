"""Evolve a neural network for XOR using NEAT-Python 2.0.0.

NEAT changes weights AND structure; no backpropagation is used in this example.
See README.md for equations, configuration, and practical applications.
API reference: https://neat-python.readthedocs.io/en/latest/xor_example.html
"""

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
