# Independent teaching versions

## Scope and acceptance criteria

Add `from_scratch/` to each of the fourteen algorithm/project folders. Preserve
the current scripts, datasets, and notebooks. Course versions retain their
notebook's problem and named operations, with documented correctness fixes;
the notebook itself remains the exact original reference. Supplements expose
their own algorithm rather than delegating to an optimizer package.

Every teaching version must use only Python's standard library, run without
site-packages, and contain executable algorithm code rather than import the
parent implementation. Keep English source comments and documentation. Copying
already explicit standard-library algorithms is appropriate: inventing a second
variant would obscure the comparison. Remove optional plotting dependencies.

Implement list-based clonal image handling, a dense neural network with explicit
forward/backward passes and Adam, full-covariance CMA-ES with an explicit symmetric
eigensolver, and feedforward NEAT with innovation alignment, structural mutation,
speciation, and crossover. State all differences from library implementations.
MNIST remains the course neural problem; accept local IDX files without downloads
and provide a clearly labeled tiny offline demonstration for practical execution.

Each new README maps the problem, representation, equations, operations, run
commands, provenance, differences, and limitations. Link all fourteen parent
READMEs and the root guide to these versions. Include all three immune extras
and both ACO graphs. The benchmark must call the teaching ABC implementation.

## Ordered verification slices

1. Add regression requirements first and observe missing-version failures.
2. Copy explicit standard-library examples; fix local data/helper paths and
   replace graphical output with textual reporting. Verify their execution.
3. Implement and test list-based clonal selection and dense neural training,
   including numerical gradient and Adam checks and local data parsing.
4. Implement and test eigendecomposition/CMA-ES and NEAT structural mechanics.
5. Complete per-project explanations and root navigation; run all old/new tests,
   execute every teaching entry point with `python -S`, and check docs/syntax.

No dependency installation, commits, or network dataset downloads are needed.

## Completed verification

All five slices are complete. The focused suite passes without site-packages;
all eighteen teaching entry points execute from an unrelated directory. The full
runner reports fifteen passing suites, 106 discovered tests, and one explicit
TensorFlow-dependent skip. Original parent Python files and notebooks were not
modified. Documentation links, syntax, delimiters, and whitespace were checked.
