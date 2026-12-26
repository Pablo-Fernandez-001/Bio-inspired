# Feedforward NEAT From Scratch

**Supplement created for this repository.** No course notebook exists for NEAT.
The parent uses NEAT-Python; this independent implementation exposes the core
mechanisms using dictionaries, lists, math, and random only.

[Current project guide](../README.md) | [Parent/library mathematics](../MATHEMATICS.md) | [Repository guide](../../README.md)

## Problem, genotype, and network execution

Evolve XOR from the four cases (00 -> 0, 01 -> 1, 10 -> 1, 11 -> 0). Initially,
each genome has two inputs (-1 and -2), one output (0), two direct connections,
and no hidden nodes. No hidden XOR solution is inserted and no gradient training
is used. Fitness is `4 - total_squared_error`, with a target of 3.9.

`biases` maps node IDs to biases. `connections` maps innovation IDs to records
containing source, target, weight, and enabled status. `fitness` stores an
evaluated score; copied offspring are invalidated before evaluation.
`network_order()` constructs a topological execution order, and `activate()` uses:

$$
a_j=\frac{1}{1+\exp(-\operatorname{clip}(5z_j,-60,60))},\qquad
z_j=b_j+\sum_{i\to j\text{ enabled}}w_{ij}a_i,
$$

$$
F(g)=4-\sum_{(x,y)\in\mathrm{XOR}}(a_0(g,x)-y)^2.
$$

The clipping prevents exponential overflow. Disabled edges remain genes but do
not participate in network execution. A direct sigmoid of two affine inputs
cannot separate XOR; hidden structure can represent nonlinear combinations.
The parent mathematical guide derives this limitation.

## Innovations and structural mutations

`Innovations.connection(source, target)` assigns a stable historical number to
an endpoint pair. `Innovations.split()` also records the hidden node and two
new connection IDs for splitting a particular ancestral edge. If two genomes
experience that same split, their homologous genes receive the same IDs. A
single tracker persists for the run; this is the explicitly chosen historical
reuse convention, not a copy of NEAT-Python's complete implementation.

`split_connection()` disables i -> j with weight w and adds i -> h with weight
1 and h -> j with weight w, initializing the hidden bias to zero. With an
identity hidden activation the contribution would be preserved exactly; with
the sigmoid used here, it generally changes. A repeated split whose hidden node
is already stored is skipped rather than overwriting evolved parameters.

`add_connection()` enumerates legal choices and chooses one randomly. Inputs
cannot be targets, output cannot be a source, and `would_cycle()` rejects any
new backward path. It considers disabled edges too, so toggling or crossover
cannot later expose a stored cycle. This is stricter than checking only the
currently enabled phenotype. Existing disabled connections can be re-enabled.

## Parameter mutation and crossover

Weight mutation makes one exclusive draw: probability 0.8 adds Gaussian noise
with standard deviation 0.5; the next probability 0.1 replaces with N(0,1);
otherwise the weight stays. Bias uses 0.7 perturbation and 0.1 replacement.
Mutated/replaced parameters are bounded to [-30,30]. Each connection independently
toggles enabled status with probability 0.01. A node split is attempted with
probability 0.08 and connection addition with probability 0.25. These are visible
teaching parameters, not the parent's configuration-file settings.

`crossover()` aligns matching connections by innovation number and randomly
inherits each matching connection from one parent. Unmatched genes come from
the fitter parent; equal-fitness ties randomly choose that parent. If either
matching parental gene is disabled, the child keeps it disabled with probability
0.75. Matching biases are also sampled from either parent. Every mutable record
is copied so child mutation cannot modify a parent.

## Species and explicit fitness sharing

`compatibility()` uses a paper-style connection distance rather than the
NEAT-Python node-plus-connection formula described in the parent guide:

$$
\delta(g,h)=\frac{E+D}{N}+0.4\overline{|w_g-w_h|}.
$$

E counts unmatched innovations beyond the other genome's largest innovation;
D counts other unmatched innovations. N is the larger connection count, or
one when that count is below twenty. The weight average covers matching genes,
with zero contribution when none match. Bias differences and enabled flags are
not separate distance terms here.

`speciate()` scans the current population and assigns a genome to the first
representative with distance below 3.0, creating a group when needed. The first
member represents each group; groups are rebuilt each generation, so their
indices are not persistent biological identities.

Sharing individual fitness within species s gives:

$$
F_i^{\rm shared}=F_i/|s|,\qquad
A_s=\sum_{i\in s}F_i^{\rm shared}=\operatorname{mean}_{i\in s}F_i.
$$

`run()` copies one champion from each species, then chooses a species for each
remaining child proportionally to A_s by explicit roulette. Within that species,
parents are sampled from the best 20%, retaining at least two candidates when
available. Random offspring allocation, rather than fixed rounded quotas,
preserves exactly the requested total population size. XOR fitness is nonnegative;
this sharing rule is tailored to that fitness range. If all species shares are
zero, equal weights give each species the same chance rather than dividing by zero.

## Search loop and output

Each generation evaluates the actual population, updates an external best-so-far
copy, forms species, and reproduces unless the fitness target or budget ends the
run. The archive is for reporting, not an extra injected individual. Output has
the winner, its score, best-history, species-count history, and the exact number
of evaluated genomes. Every evaluation uses all four XOR cases.

From the repository root:

```powershell
python -S -B NEAT/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -k neat -v
```

The checked default seed-7 run reaches fitness about 3.94736 after 5,100 genome
evaluations, classifying all four cases correctly. This is an observed run, not
a supplied solution or convergence guarantee. Tests check shared innovation IDs,
split semantics, cycle prevention, crossover copies, identity distance, actual
population evolution, and consistency between the reported winner and its score.

## Differences and application limits

This implementation demonstrates historical alignment, topology growth,
speciation, sharing, crossover, and weight evolution. It deliberately omits
connection/node deletion, persistent species representatives, stagnation removal,
library quota smoothing, recurrent networks, configuration parsing, checkpointing,
and automatic extinction recovery. It is a transparent feedforward NEAT teaching
variant, not an API-compatible reimplementation of NEAT-Python.

For simulated controllers, inputs, outputs, fitness, and episode evaluation
would need an explicit new task definition. This source fixes two inputs and
one output for XOR; it does not claim to be a general controller framework.
All four cases are used for selection, so there is no held-out generalization
claim. See the parent mathematical guide for the original paper link and the
different pinned-library choices.
