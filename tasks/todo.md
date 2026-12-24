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
