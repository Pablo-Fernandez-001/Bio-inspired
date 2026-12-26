# Genetic Programming: Evolve an Expression

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material; not in the course syllabus.**
[Back to the project guide](../README.md)

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Genetic-Programming/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run and files

```powershell
python Genetic-Programming/main.py
python -B -m unittest discover -s Genetic-Programming -v
```

[main.py](main.py) contains the tree interpreter, genetic operators, and symbolic
regression example. [test_gp.py](test_gp.py) checks known expressions, safe
arithmetic, immutable replacement, depth limits, and learning. Only the standard
library is used; no generated text is passed to Python's `eval()`.

## What evolves?

In the course genetic algorithm, genes choose flights. In this example the
individual is a mathematical expression represented as a tree. Its structure,
operators, variable occurrences, and constants can change.

```text
        add
       /   \
     mul   const(1)
    /   \
   x     x
```

This tree means `x*x+1`, encoded as
`('add', ('mul', ('x',), ('x',)), ('const',1))`.
An operator has two children; terminals are x or a constant. Immutable tuples
let children reuse subtrees without mutating parent expressions.

The permitted operators are add, subtract, multiply, and protected divide.
Generated constants come from `{-2,-1,0,1,2}`. These choices define the language
the search can express; no optimizer can discover an unavailable primitive.

## Task and data separation

The target observations are generated from `y=x^2+x+1`. TRAIN has nine x values
from -2 to 2 in steps of 0.5. TEST contains six other points, including -2.5 and
2.5 outside that interval. Selection sees TRAIN only. TEST is evaluated after
selection to illustrate interpolation and limited extrapolation.

The generator creates data using the target formula, but it does not insert
that formula as a predefined candidate. A dataset this small and noiseless is
a demonstration, not evidence of reliable scientific law discovery.

## Interpreter and protected arithmetic

`evaluate(tree,x)` recursively computes child values before applying the root
operator. Protected division is:

```text
pdiv(a,b) = a/b if abs(b) > 1e-8, otherwise 1
operator_output = clip(computed_value, -1e6, 1e6)
```

A random denominator can be zero, so ordinary division would crash many
candidates. Protection keeps the search running, but changes the mathematical
function near zero. Output clipping also changes large-value behavior. The
printed expression uses `pdiv` to expose this distinction.

For example, `pdiv(x,0)` returns 1 rather than infinity. The clipping and
protected divide belong to this interpreter, not to unrestricted algebra.

## Fitness equations

For expression T, training pairs `(x_i,y_i)`, and M training observations:

```text
MSE(T) = (1/M)*sum_i [evaluate(T,x_i)-y_i]^2
score(T) = MSE(T) + 0.001*node_count(T)
```

Smaller is better. Node count includes operators and terminals. `x*x+x+1`
can be represented with three operator nodes and four terminals, so an exact
seven-node solution has score `0.007`, not zero. A terminal x alone has one
node; a full depth-5 binary tree can have up to `2^6-1=63` nodes.

The node penalty is parsimony pressure: equally accurate expressions are
rewarded for being smaller. It can deliberately accept slightly more prediction
error for a sufficiently shorter expression. Raw MSE and penalized score are
different metrics and both are reported or returned.

## Selection and reproduction

The population starts with 100 random trees of maximum depth 3. At each recursive
construction step, a terminal is forced at depth zero; otherwise a 25% draw
can end the branch early. This allows different tree shapes.

Each generation ranks candidates by score and preserves two elites. A parent
tournament samples three candidates and selects the lowest score. For a child:

- With probability 0.8, perform subtree crossover; otherwise keep the parent tree.
- With probability 0.25, mutate a subtree, including on crossed children.

These are probabilities per child, not per tree node. The two parent tournaments
can select the same individual.

### Subtree crossover

`paths()` lists node addresses: `()` is the root, `(1,)` its left child, and
`(2,1)` the left child of the right child. Choose an address in each parent,
take the donor subtree, and replace the recipient subtree.

For parent A `x+1` and parent B `x*x`, replacing A's constant subtree with B's
whole tree produces `x+(x*x)`. Choosing whole-root replacement is allowed.
If the resulting depth exceeds the maximum, the original recipient is retained.

### Subtree mutation

Select a node address and generate a new random subtree for that location.
If its path length is d and the maximum depth is H, the new subtree may have
depth at most `H-d`. This enforces the size budget structurally rather than
truncating a valid expression after creation.

`replace()` builds tuples along the changed path and leaves old tuples intact.
The tests confirm that altering a child does not alter the parent.

## Parameters, budget, and output

`run(population_size=100, generations=80, max_depth=5, seed=7)` uses a local
random generator. Population must be at least 3 for tournaments; the other
counts must be positive integers. Each whole-population score pass counts
N expression evaluations, and there are G+1 passes including initialization:
`evaluations = N*(G+1)`, or 8,100 by default. Each evaluation computes predictions
at all training points; held-out reporting is separate.

Returned fields are `tree`, `expression`, `train_mse`, `test_mse`, `nodes`,
`history`, and `evaluations`. History stores the best penalized score, which
cannot increase because elites survive. Raw training error need not be
monotone when expression size changes.

The checked default found `(x - (-1 - (x * x)))`, equivalent to `x*x+x+1` on
the demonstration range. It has seven nodes and zero measured training and
held-out MSE for these floating-point test inputs. Other seeds can find
different expressions or fail within the same budget.

## Applications and limits

Symbolic regression is useful to explore small interpretable equations or
dispatch rules when variables and allowed operators have meaningful roles.
Evaluate candidate formulas on representative held-out observations, inspect
units, reject invalid behavior, and compare against ordinary regression.
Protected arithmetic can create discontinuities and misleading simplifications.

For another task, change the data, terminals, permitted operations, and objective
together. A noisy dataset needs model selection beyond this tiny example;
generalization cannot be inferred from exact training agreement. Larger trees
increase execution cost and can overfit or grow without useful improvements.

## Exercises and source

Disable the size penalty and compare tree sizes; remove multiplication and
observe the limits of the remaining language; print one pair of parent trees
and their selected paths to follow crossover. Retain a separate evaluation set.

The [authors' Field Guide to Genetic Programming](https://digitalcommons.morris.umn.edu/cs_facpubs/1/)
introduces tree-based GP and symbolic regression. The local language,
protection thresholds, depth rules, data, and hyperparameters are teaching
choices documented here.
