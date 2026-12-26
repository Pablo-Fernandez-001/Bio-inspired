# NEAT: Evolving Neural Networks for XOR

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material; not in the course syllabus.**

[Back to the project guide](../README.md)

NEAT means **NeuroEvolution of Augmenting Topologies**. It evolves both neural
connection weights and network structure. This example uses `neat-python==2.0.0`
and a two-input XOR task. It does not use TensorFlow or backpropagation.

The existing neural-network folder fixes a `784 -> 397 -> 397 -> 10` architecture
and trains its numerical parameters with gradients. Here evolution starts with
no hidden nodes and can add or remove nodes and connections while searching.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B NEAT/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Files

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Defines XOR, computes fitness, runs evolution, and prints predictions and genes |
| [config-feedforward.ini](config-feedforward.ini) | Controls population, gene attributes, mutation, species, and reproduction |
| [requirements.txt](requirements.txt) | Pins the dependency to `neat-python==2.0.0` |
| [test_main.py](test_main.py) | Checks scoring, a known nonlinear solution, and actual population evolution |

## Install, run, and test

From the repository root, in your chosen Python environment:

```powershell
python -m pip install -r NEAT/requirements.txt
python NEAT/main.py
python -B -m unittest discover -s NEAT -v
```

The dependency is a Python implementation of NEAT. No dataset download, image,
game, Graphviz installation, or accelerator is needed. Configuration is located
relative to `main.py`, so changing the working directory does not break it.

The example was checked with Python 3.14.3 and neat-python 2.0.0. A fixed seed
helps reproduce a run in that environment; results can change with other versions
or changed settings. The dependency is already installed in the environment used
for the checked run.

## The XOR task

XOR outputs 1 when exactly one input is 1:

| Input x1 | Input x2 | Expected output y |
| --- | --- | --- |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

For binary inputs, `XOR(x1,x2) = x1 + x2 - 2*x1*x2`. The script does not supply
this formula to the network; it supplies only the four input/target pairs.

### Why start with a problem that needs hidden structure?

A single sigmoid of a weighted input sum has a linear decision boundary at
output 0.5. For XOR, correctly classifying `(0,0)` requires negative bias `b`.
The positive cases require `w1+b > 0` and `w2+b > 0`. These imply
`w1+w2+b > -b > 0`, conflicting with the negative target for `(1,1)`.
Hidden nonlinear processing resolves that conflict.

Starting with zero hidden nodes therefore makes structural evolution visible.
The initial genomes need more than weight tuning to express the complete
classification rule. XOR is a small demonstration, not evidence of performance
on large images or real control systems.

## One neuron's equation

For a node `j`, enabled incoming connections carry activations `a_i` with
weights `w_ij`. The configured aggregation is a sum:

```text
s_j = sum_i w_ij*a_i
z_j = bias_j + response_j*s_j
a_j = sigmoid_NEAT(z_j)
```

`bias` shifts the activation threshold. `response` scales the incoming sum and
is fixed at 1 in this experiment. A positive weight supports activation for
positive inputs; a negative weight inhibits it.

The installed library's sigmoid has a scale factor of 5 and clips its exponent:

```text
u = max(-60, min(60, 5*z))
sigmoid_NEAT(z) = 1 / (1 + exp(-u))
```

Thus `z=0` gives 0.5, and `z=0.2` gives about 0.7311. Clipping prevents extreme
exponent values. This is steeper than `1/(1+exp(-z))`; do not substitute the
unscaled formula when calculating this example by hand.
See the [versioned activation implementation](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/activations.py).

## Fitness: what evolution is rewarded for

For the four cases indexed by `k`, expected output `y_k`, and network output
`o_k`, `score_network()` computes:

```text
error = sum_(k=1..4) (y_k-o_k)^2
fitness = 4 - error
displayed_class = 1 if output >= 0.5, otherwise 0
```

Higher fitness is better. With sigmoid outputs and binary targets, fitness
lies between 0 and 4. An output of 0.5 on every case has total error
`4*0.25=1`, giving fitness 3. A perfect theoretical output would give fitness 4.

For outputs `[0.1,0.9,0.8,0.2]` against targets `[0,1,1,0]`, the squared errors
are `[0.01,0.01,0.04,0.04]`: total error 0.10, fitness 3.90. Squaring prevents
positive and negative errors from canceling and penalizes larger deviations.

Fitness uses continuous outputs, not rounded classes. Even after all four
classes are correct, fitness can improve as outputs approach their targets.
The stopping threshold 3.9 means total squared error at most 0.1, or mean
squared error at most 0.025. It is not a 97.5% test-accuracy claim.

This callback pattern follows the [official XOR walkthrough](https://neat-python.readthedocs.io/en/latest/xor_example.html).
All four possible XOR inputs are used for fitness; there is no held-out dataset.

## Genome, network, and historical markings

A **genome** is a description of a candidate network. Its node genes store
attributes such as bias and activation; its connection genes store endpoints,
weight, an enabled flag, and an innovation identifier. A **network** is the
executable computation created from that description.

Input keys are `-1` and `-2`; output key is `0`. Input pins are not stored as
ordinary node genes. Hidden node IDs need not be consecutive after evolution.

NEAT's historical markings help match corresponding connection genes during
crossover even when parent structures differ. Speciation protects developing
structures from being compared only against already successful alternatives;
incremental structural growth starts the search small. These are central ideas
in the [original Stanley and Miikkulainen paper](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf).

## Evolution, step by step

1. Create 150 genomes with two inputs connected directly to one output.
2. Build a feedforward network for each genome and evaluate all four XOR cases.
3. Assign the resulting score to `genome.fitness`.
4. Check the fitness threshold; if reached, return the best genome.
5. Remove unprotected stagnant species and allocate offspring to surviving species.
6. Keep species elites, choose parents, cross genes, and mutate the children.
7. Group the new genomes by compatibility and evaluate the next generation.
8. Stop after at most 300 evaluated generations if the target is not reached sooner.

The library performs steps involving genes, species, and reproduction. The
local code defines the task, evaluator, run setup, and presentation. The best
genome returned when the budget runs out is not automatically a solved task.

### Structural mutation

Adding a node splits an existing connection:

```text
before: input_i -- weight w --> node_j
after:  input_i -- weight 1 --> new_node -- weight w --> node_j
```

The old connection is disabled, and the new node initially has zero bias in
this library version. A sigmoid in the new path can change its behavior, so
splitting does not guarantee identical output. Other structural mutations add
or delete connections or remove hidden nodes. Feedforward mode prevents new
connections that would create cycles.

### Weight and bias mutation

For a weight `w`, one uniform draw `r` selects the following configured outcome:

```text
r < 0.8:        w_new = clip(w + epsilon, -30, 30), epsilon ~ N(0, 0.5^2)
0.8 <= r < 0.9: w_new = clip(new draw from N(0, 1), -30, 30)
otherwise:      keep w
```

Perturbation is a small random step; replacement is a fresh value. Bias uses
the same pattern with perturbation probability 0.7 and replacement probability
0.1. The remaining probability is 0.2 for an unchanged bias. These probabilities
describe attribute mutation, not the total probability that a whole genome
changes. See the [versioned attribute code](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/attributes.py).

### Crossover

Corresponding genes can inherit attributes from either parent. Unmatched
structure is inherited according to the library's fitter-parent rules.
Historical matching is needed because a plain array slice, as used for flight
schedules, does not identify equivalent connections in networks of different
shapes. Mutation then changes numerical attributes or structure in the child.

## Species: what compatibility distance measures

The original paper introduces the conceptual compatibility equation:

```text
delta = c1*E/N + c2*D/N + c3*W_bar
```

`E` counts excess genes beyond the other genome's historical range, `D` counts
other unmatched (disjoint) genes, `N` normalizes genome size, and `W_bar` is the
average difference of matching weights. The coefficients control their
relative influence. This explains the idea, but it is not the exact formula
used by this installed library's default distance.

In `neat-python` 2.0.0, the default distance is the sum of normalized node and
connection distances:

```text
delta_nodes = (sum of matching node distances + c_disjoint*unmatched_nodes)
              / maximum node count
delta_edges = (sum of matching edge distances + c_disjoint*unmatched_edges)
              / maximum connection count
delta = delta_nodes + delta_edges
```

An empty component contributes zero. Matching node distance includes absolute
differences in bias, response, and time constant, plus penalties for different
activation or aggregation. Matching edge distance includes absolute weight
difference and a penalty for differing enabled states. These matching-gene
terms use `compatibility_weight_coefficient`. See the versioned
[genome distance](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/genome.py)
and [gene distance](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/genes.py) implementations.

The local coefficients are `c_disjoint=1.0` and `c_weight=0.5`. For two identical
one-output-node genomes with two matching edges and only one edge differing in
weight by 2, the node term is 0 and the edge term is `(0.5*2)/2=0.5`.
This is genetic similarity, not how similarly the networks classify inputs.

## Configuration reference

Every setting explicitly written in the local INI file belongs to one of the
groups below. Values are experiment choices, not universal NEAT constants.
The [official configuration reference](https://neat-python.readthedocs.io/en/latest/config_file.html)
describes the public settings; the versioned source resolves implementation details.

### Population and topology

| Setting | Local value | Effect |
| --- | --- | --- |
| `fitness_criterion` | `max` | Use best population fitness for stopping |
| `fitness_threshold` | `3.9` | Target total squared error at most 0.1 |
| `pop_size` | `150` | Number of genomes in a generation |
| `no_fitness_termination` | `False` | Allow early stop on fitness |
| `reset_on_extinction` | `False` | Raise an extinction error instead of silently restarting |
| `num_inputs`, `num_outputs` | `2`, `1` | Task interface |
| `num_hidden` | `0` | No initial hidden nodes |
| `feed_forward` | `True` | No recurrent computation |
| `initial_connection` | `full_direct` | Connect inputs directly to output initially |
| `conn_add_prob`, `conn_delete_prob` | `0.5`, `0.5` | Attempt edge additions/deletions |
| `node_add_prob`, `node_delete_prob` | `0.2`, `0.2` | Attempt node additions/deletions |
| `single_structural_mutation` | `False` | More than one structural operation may be attempted per child |
| `structural_mutation_surer` | `default` | Follow the library's default fallback policy |

An attempted structural mutation can do nothing if no valid operation exists.
These rates do not mean the graph gains half a connection or grows every time.

### Activation, aggregation, and numerical attributes

| Setting group | Values | Meaning |
| --- | --- | --- |
| `activation_default`, `activation_options`, `activation_mutate_rate` | `sigmoid`, `sigmoid`, `0` | Keep the activation choice fixed |
| `aggregation_default`, `aggregation_options`, `aggregation_mutate_rate` | `sum`, `sum`, `0` | Keep incoming aggregation fixed |
| `bias_init_mean`, `bias_init_stdev`, `bias_init_type` | `0`, `1`, `gaussian` | Initial bias distribution |
| `bias_min_value`, `bias_max_value` | `-30`, `30` | Bias clipping bounds |
| `bias_mutate_rate`, `bias_mutate_power`, `bias_replace_rate` | `0.7`, `0.5`, `0.1` | Bias perturbation chance, normal-step standard deviation, replacement chance |
| `weight_init_mean`, `weight_init_stdev`, `weight_init_type` | `0`, `1`, `gaussian` | Initial/replacement weight distribution |
| `weight_min_value`, `weight_max_value` | `-30`, `30` | Weight bounds |
| `weight_mutate_rate`, `weight_mutate_power`, `weight_replace_rate` | `0.8`, `0.5`, `0.1` | Weight mutation controls, as in the equation above |
| `response_init_mean`, `response_init_stdev`, `response_init_type` | `1`, `0`, `gaussian` | Constant initial response 1 |
| `response_min_value`, `response_max_value` | `-30`, `30` | Allowed response bounds |
| `response_mutate_rate`, `response_mutate_power`, `response_replace_rate` | `0`, `0`, `0` | Keep response unchanged |
| `enabled_default`, `enabled_mutate_rate` | `True`, `0.01` | Initial enabled state and chance to attempt reassignment |
| `enabled_rate_to_true_add`, `enabled_rate_to_false_add` | `0`, `0` | No extra state-specific reassignment rate |

Boolean reassignment need not flip the previous state. A disabled connection
remains stored but does not carry a signal. The printed `time_constant` stays
at the library default 1 here; this feedforward network does not use it for
temporal integration.

### Compatibility, stagnation, and reproduction

| Setting | Value | Meaning |
| --- | --- | --- |
| `compatibility_disjoint_coefficient` | `1.0` | Weight of unmatched structure in distance |
| `compatibility_weight_coefficient` | `0.5` | Scale of matching-gene differences |
| `compatibility_threshold` | `3.0` | Distance threshold used for species assignment |
| `species_fitness_func` | `max` | Track a species' best fitness for stagnation |
| `max_stagnation` | `20` | Stagnation window in generations |
| `species_elitism` | `2` | Protect two species from stagnation removal |
| `elitism` | `2` | Preserve up to two elites per surviving species |
| `survival_threshold` | `0.2` | Top fraction eligible as parents, with the library's minimum-parent rule |
| `min_species_size` | `2` | Requested minimum offspring allocation per surviving species |

Species protection and individual elitism are different. Offspring allocation
uses normalized mean species fitness, not the `max` statistic used to track
stagnation. In this version:

```text
adjusted_species_fitness = (mean_species_fitness - minimum_surviving_fitness)
                          / max(1, maximum_surviving_fitness - minimum_surviving_fitness)
```

Allocation also respects species sizes, rounding, and minimums; it is not a
simple global roulette wheel over individuals. The implementation is in the
[versioned reproduction code](https://github.com/CodeReclaimers/neat-python/blob/v2.0.0/neat/reproduction.py).

## How to read the program and its output

| Function / object | What to follow |
| --- | --- |
| `XOR_CASES` | Four pairs of inputs and expected scalar labels |
| `score_network()` | Compute continuous outputs and squared-error fitness |
| `evaluate_genomes()` | Build each network and assign its genome's fitness |
| `run()` | Load configuration, seed a population, attach progress reporting, and evolve |
| `main()` | Print the winner's score, structure summary, predictions, and genes |

`StdOutReporter(False)` prints generation summaries without the full species
detail table. `size: (nodes, enabled_edges)` in library output counts stored
non-input node genes, including outputs; it does not mean hidden nodes alone.
The local summary separately prints stored hidden nodes. Some stored nodes or
enabled edges can be disconnected from the final output and unused by execution.

In the checked run with seed 7 and the pinned version, the target was reached
at generation index 74 (the 75th evaluated generation):

```text
Best fitness: 3.958867 / 4.0
Stored hidden nodes: 2; enabled connections: 6
Fitness target reached: True
(0.0, 0.0) -> 0.147387 -> 0 (0)
(0.0, 1.0) -> 0.985151 -> 1 (1)
(1.0, 0.0) -> 0.868935 -> 1 (1)
(1.0, 1.0) -> 0.044849 -> 0 (0)
Correct XOR cases: 4/4
```

This records one observed result, not a convergence guarantee. Inspect `weight`,
`bias`, `enabled`, endpoints, and `innovation` in the final genome to connect
the learned structure with the equations.

## Where NEAT can be applied

A simulator can supply observations to a candidate controller and return a
fitness based on its behavior. Examples include balancing a pole, navigating
a small simulated environment, or choosing actions in a simple game. The
original paper investigates control benchmarks; this repository implements XOR
only. For another task, replace the evaluator and match the input/output counts.

Before a controller experiment, define what an input means, how an output becomes
an action, episode length, reset conditions, failure penalties, and fitness
aggregation over multiple trials. Different genomes should face comparable
conditions. Random environments require multiple evaluation episodes or another
justified noise-handling strategy.

NEAT is useful to study when topology is part of the search and task performance
is measurable without differentiating through the environment. It can be
expensive when each candidate requires long episodes. It is not automatically
a better choice than gradient training, a fixed-topology search, or a simpler
controller.

## Experiments and limitations

Change one setting at a time: disable node additions to explore the initial
topology's limitation, vary population size to compare search breadth, or vary
compatibility threshold to examine species formation. Record fitness,
evaluations, topology sizes, and outcomes across seeds. Turning off node additions
does not prove a general statement about all architectures; it constrains this
particular starting architecture.

The three tests check a constant-output baseline, a hand-constructed nonlinear
XOR network, and two real generations with score verification. A full demo run
separately confirmed 4/4 XOR classifications. There is no model export,
checkpoint, visualization dependency, or generalization benchmark in this small
example. The genome is printed for inspection rather than saved automatically.
