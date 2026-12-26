# Extension Verification

- [x] NSGA-II: dominance, fronts, crowding, elitist selection, bounded demo.
- [x] CMA-ES: finite state, positive covariance, repeatability, numerical convergence.
- [x] Genetic programming: tree interpretation, protected arithmetic, bounded operators, regression.
- [x] Islands: isolated reproduction, synchronous migration of 1 or 2 individuals, readable ancestry.
- [x] Benchmarks: equal evaluation budgets, shared bounds, multiple seeds, random baseline.
- [x] Documentation: equations, applications, source links, course/extra labels, working commands.
- [x] Final checks: 42 tests in 8 isolated suites pass; all five new demos execute;
  54 local links across 12 guides resolve. Course transcription files were preserved.

## Colosseum follow-up

- [x] Implement analytical policy duels, league fitness, reproduction, and knockout.
- [x] Seven focused tests pass, including cycles, ties, byes, and ancestry.
- [x] Document equations, scoring limitations, applications, and supplemental origin.
- [x] Combined runner: 49 tests in 9 suites pass; 13 guides and all 60 local
  documentation links validated. The standalone colosseum demo executes successfully.

## Clonal transcription review (2026-12-24)

- [x] Reproduced and corrected image truncation, misleading best reporting,
  import execution, rounded clone counts, shared clone lists, and zero-rate mutation.
- [x] Preserved the course's replacement cycle; added an independent reporting
  archive, exact clone allocation, validation, comments, and a console-only mode.
- [x] Updated the folder guide and root status; pinned checked NumPy/Matplotlib
  dependencies; kept the original course notebook and target pattern unchanged.
- [x] Nine clonal regression tests added, including headless image/curve rendering.
  Combined runner passes all 58 tests in 9 suites; documentation links validated.

## Mathematical documentation expansion (2026-12-24)

- [x] Add shared mathematical foundations and 13 folder-specific MATHEMATICS.md
  guides, with defined symbols, derivations, worked examples, assumptions,
  application limits, and implementation-specific rules; cover all four immune
  families separately. Keep documentation in English.
- [x] Link mathematical development from all folder READMEs and the root index;
  retain the distinction between course material and supplements.
- [x] Read the existing PSO time-allocation notebook, derive its objective and
  analytical optimum 71/78 with a supporting-line certificate, and document
  memory, double-velocity, feasibility, and reporting limitations. Preserve its
  notebook and the empty learner-owned main.py.
- [x] Verify 134 local links across 28 guides, numerical worked examples,
  softmax gradients, covariance normalization, and correspondence with executable
  helpers: 241 structural/numerical checks pass. Validate math delimiters and
  equation braces in all 14 mathematical guides; git diff --check passes.
- [x] Change documentation only. No Python algorithm, dependency, test, or
  course notebook was modified by this follow-up; prior suite results above
  remain historical results rather than a new full-suite execution.

## Course code cleanup (2026-12-25)

- [x] Reproduce genetic, differential, and neural import failures with tests
  before changing implementations; keep PSO out of the edit scope.
- [x] Genetic: explicit route loading, correct indices and Brussels code,
  bounded copy-on-mutation, elite-only parent selection, cached elite scores,
  reusable time conversions, final evaluated best, and separate reporting.
- [x] Differential: silent validated nutrient scoring, distinct donor identities,
  snapshot generations, cached parent scores, local random state, and optional
  plotting; retain the course's absolute difference and no forced coordinate.
- [x] Neural: reusable validated preprocessing, unchanged dense architecture,
  lazy TensorFlow/plotting/image dependencies, portable image handling, explicit
  training budget, correct example labels, and an import-safe entry point.
- [x] Clonal: simplify loops, reuse evaluated affinities, and avoid sorting for
  a single maximum. Complete seed-7 result matches the pre-cleanup baseline.
- [x] Update root/folder READMEs and affected mathematical guides; retain the
  derivations and distinguish original mistakes from current behavior.
- [x] Run all 12 isolated suites: 73 tests discovered, 72 pass, one TensorFlow
  model/training smoke test skipped because TensorFlow is not installed.
  Genetic and differential demos execute; neural CLI help works without TensorFlow.
- [x] Four edited scripts parse; all 150 local documentation links resolve.
  Whitespace checks pass for edited paths; the learner's ongoing PSO diff is
  intentionally excluded. No full MNIST training or timing benchmark performed.

## PSO course transcription review (2026-12-25)

- [x] Reproduce the import failure before editing; check all callers and keep
  the learner's Ant Colony folder and original PSO notebook outside edit scope.
- [x] Correct the six-value profile, invalid list indexing, missing evaluator
  arguments, shadowed functions, global particle references, and history scoring.
- [x] Use named particle state, actual historical personal/global memory,
  independent copies, one velocity proposal per move, and cached objective scores.
- [x] Retain the course coefficients and shared scalar random factors; explicitly
  document the added nonnegative/proportional-budget repair and applied velocity.
- [x] Add local seeded randomness, synchronous swarm moves, an import-safe entry
  point, optional plotting, concise results, and analytical-gap reporting.
- [x] Nine PSO tests pass, including 500 repaired proposals, exact objective and
  velocity examples, memory preservation, full evaluation accounting, and a
  headless plot. The default demo reports fitness 0.8924314603 in 2020 calls;
  the independently known optimum remains 71/78 rather than an injected solution.
- [x] Combined runner: 82 tests discovered across 13 suites; 81 pass and one
  TensorFlow smoke test is skipped because TensorFlow is absent.
- [x] Update PSO operational/mathematical guides and root status; validate 154
  local links across 28 guides, equation delimiters/braces, syntax, and whitespace
  for edited paths. No wall-clock benchmark or Ant Colony review performed.

## Ant Colony course transcription review (2026-12-26)

- [x] Reproduce five-node AD selection failure and noisy four-node imports before
  rewriting; retain the original notebooks and supplied problem comments.
- [x] Correct four-node AC continuations and BC/CB distances from the images;
  remove nonexistent five-node AD choices and storage-order route construction.
- [x] Share validated edge-state construction, stable pheromone/distance
  probabilities, cached route costs, batch deposits, and archived best routes.
- [x] Retain evaporation before colony construction and deposits after all ants;
  use local seeded randomness and independent graph state for every run.
- [x] Thirteen ACO tests pass, including exact calculations, malformed paths,
  invalid graphs, roulette boundaries, extreme ratios, 200 completed routes,
  reproducibility, input preservation, and storage-order independence.
- [x] Both executable demos find independently enumerated minima: AB,BD costs
  16; AB,BD,DE costs 15. Each default run evaluates 50 completed routes.
- [x] Add the folder README and mathematical derivations, exact route tables,
  implementation limits, application guidance, and root/foundations links.
- [x] Full runner: 14 suites, 95 tests, 94 passed, one TensorFlow smoke test
  skipped because TensorFlow is absent; no failing suite.
- [x] Parse repository Python sources; check 171 local links across 30 guides,
  Markdown fences, display-math delimiters/braces, and edited-path whitespace.
  No full MNIST training, GitHub rendering check, or timing benchmark performed.

## Independent teaching versions (2026-12-26)

- [x] Add an independent from_scratch folder to all fourteen projects, keeping
  all existing Python implementations, notebooks, inputs, and dependencies intact.
- [x] Retain course problems and reviewed corrections; copy already explicit
  standard-library implementations rather than invent unnecessary variants.
- [x] Include both ACO graphs and all three immune extras. Remove plotting-only
  dependencies; retain a shared flight dataset and use the teaching ABC in benchmarks.
- [x] Implement list-based clonal display, dense forward/backward passes and
  bias-corrected Adam, full-covariance CMA-ES with Jacobi rotations, and feedforward
  NEAT with historical innovations, species, sharing, crossover, and topology growth.
- [x] Document equations, operators, provenance, original/library differences,
  execution, and limitations in fourteen new READMEs; link every parent and root README.
- [x] Provide local raw/gzip MNIST IDX loading and an explicitly labeled small
  synthetic offline demo; do not claim full MNIST training was performed.
- [x] Eleven new tests pass both normally and with python -S, including execution
  of eighteen teaching entry points from another working directory, gradient
  checks, exact Adam updates, IDX validation, eigen reconstruction, convergence,
  historical innovation semantics, and preservation of reviewed course models.
- [x] Full runner: fifteen suites, 106 tests, 105 passed, one TensorFlow smoke
  test skipped because TensorFlow is absent; no failures.
- [x] Check 242 local links across 44 guides, Markdown/math delimiters, repository
  Python syntax, and whitespace. Preserve original mixed README line endings.
  Full MNIST training, GitHub rendering, and timing comparisons remain unchecked.
