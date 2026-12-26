# Educational Extensions Plan

Scope: add NSGA-II, positive-weight CMA-ES, tree genetic programming, a synchronous
island genetic algorithm, and fair bounded optimization benchmarks. Preserve all
course transcriptions and leave particle swarm and ant colony to the learner.

Deliver each algorithm as a runnable, commented English example with equations,
worked calculations, application guidance, limitations, and meaningful tests.
Use standard-library implementations except NumPy for CMA-ES linear algebra.

Order: NSGA-II -> CMA-ES -> genetic programming -> islands -> benchmarks -> index.
Each module is independently testable. Benchmarks reuse the existing ABC module;
documentation links all additions and explicitly labels course versus extra work.

Verification: test each slice before continuing; run all example suites in isolated
processes at the end; execute every new demo; check documentation links and match
recorded results to actual runs. No course algorithm is rewritten by this task.

Follow-up: add a standalone competitive colosseum with analytical policy duels,
round-robin fitness, reproduction traces, a separate elimination bracket, and
independent exploitability diagnostics. Document its supplemental origin and
its distinction from island migration and parent tournament selection.

Clonal review follow-up: the learner completed the course transcription and
requested corrections. Preserve its algorithmic steps, reproduce and repair
clone allocation, aliasing, reporting, import, and image-shape issues; explain
the exact changes in English and distinguish archived results from elitism.

Mathematical documentation follow-up: add shared prerequisites and a detailed
MATHEMATICS.md per algorithm folder. Derive objectives, distributions, gradients,
operator effects, and diagnostics; distinguish heuristic design choices from
identities and convergence claims. Cover all four immune families. Document
the empty PSO course placeholder without implementing it. Link every folder guide
and the main index, verify worked numbers and local links, and preserve all
learner-owned Python transcriptions.

Course cleanup follow-up: while the learner continues PSO, review only the
genetic, differential, neural, and clonal main.py implementations. Keep the
course objective/architecture/operator choices, reproduce existing faults with
tests, separate reusable functions from CLI execution, remove repeated work,
and update operational and mathematical guides. Preserve the PSO working file,
course notebooks, datasets, supplemental algorithms, and dependencies. Verify
the isolated suites, executable numerical demos, documentation links, and the
clonal seed-7 baseline; report TensorFlow-dependent verification separately.
