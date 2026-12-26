# Bio-inspired Artificial Intelligence

Learning examples of algorithms inspired by evolution, the immune system, and
the nervous system. The course folders contain a notebook and a Python file
used to study or transcribe its steps. The immune-system folder also contains
three independent examples marked `[Extra]`. The `NEAT` folder adds an executable
neuroevolution example with its own pinned dependency and configuration. The
`Artificial-Bee-Colony` folder adds a fully explained numerical swarm optimizer.
Further supplements cover multiobjective optimization, covariance adaptation,
symbolic regression, island migration, and reproducible benchmark comparisons.

The goal is to understand how a problem is represented, how a solution is
evaluated, and why each algorithm changes its candidates in a particular way.
Documentation, code comments, and the extra examples use English.

## Learn the algorithms without third-party libraries

Every project now has an independent `from_scratch/` subfolder. Read its
`README.md` and execute its `main.py` to follow the actual operators, scoring,
updates, and data structures. These versions use only Python's standard library:
`math` provides elementary functions, `random` provides draws, and ordinary lists
and dictionaries hold algorithm state. No numerical or optimization package
performs the algorithm, and the code does not import the parent implementation.

Course versions retain the notebook's problem and explain corrections already
made during review. A notebook is still the exact original reference; an
optimized Python version intentionally does not preserve broken cells verbatim.
The added projects implement their own mechanisms. Several were already written
from scratch, so their independent copies keep the same algorithm rather than
inventing an unnecessary new variant. All explanations and comments use English.

| Project | Origin | Independent version |
| --- | --- | --- |
| Genetic Algorithms | Course section 2: flight choices | [Code and guide](Genetic-Algorithms/from_scratch/README.md) |
| Differential Evolution | Course section 3: nutrient proportions | [Code and guide](Differential-Evolution/from_scratch/README.md) |
| Artificial Neural Networks | Course section 4: digit classification | [Explicit forward/backward passes and Adam](Artifitial-Neural-Networks/from_scratch/README.md) |
| Clonal Selection and immune extras | Course section 5 plus three supplements | [List-based image search and extras](Clonal-Selection-Algorithm/from_scratch/README.md) |
| Particle Swarm Optimization | Course section 6: time allocation | [Code and guide](Particle-Swarm-Optimization/from_scratch/README.md) |
| Ant Colony Optimization | Course section 7: both graph problems | [Code and guide](Ant-Colony-Optimization/from_scratch/README.md) |
| NEAT | Supplement | [Explicit innovations, species, and reproduction](NEAT/from_scratch/README.md) |
| Artificial Bee Colony | Supplement | [Code and guide](Artificial-Bee-Colony/from_scratch/README.md) |
| NSGA-II | Supplement | [Code and guide](NSGA-II/from_scratch/README.md) |
| CMA-ES | Supplement | [Explicit matrix operations and eigensolver](CMA-ES/from_scratch/README.md) |
| Genetic Programming | Supplement | [Code and guide](Genetic-Programming/from_scratch/README.md) |
| Island Model | Supplement | [Code and guide](Island-Model/from_scratch/README.md) |
| Colosseum Model | Supplement | [Code and guide](Colosseum-Model/from_scratch/README.md) |
| Optimization Benchmarks | Supplement: experiment workflow | [Code and guide](Optimization-Benchmarks/from_scratch/README.md) |

For example, from the repository root:

```powershell
python -S -B Ant-Colony-Optimization/from_scratch/main.py
python -S -B NEAT/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages. The new tests also execute every teaching
entry point this way from another working directory, including both ACO cases
and the three immune extras. `python -B run_tests.py` includes the new suite as
well as all existing project suites. The parent scripts retain their current
interfaces and dependencies.

The neural demo uses a tiny, explicitly labeled synthetic glyph dataset and
smaller hidden layers so it can run offline. Local MNIST IDX files and the course
784 -> 397 -> 397 -> 10 architecture are supported separately; a full pure-Python
MNIST training run is much slower and has not been verified. The NEAT teaching
variant also documents differences from NEAT-Python, rather than claiming exact
library parity. CMA-ES retains full covariance and replaces NumPy linear algebra
with visible list operations and Jacobi rotations.

## Mathematical development: equations, derivations, and assumptions

Start with [Mathematical foundations and the full reading map](docs/MATHEMATICAL-FOUNDATIONS.md).
It develops optimization notation, units, constraints, probability, covariance,
loss functions, archives, numerical arithmetic, and experimental interpretation.

Every algorithm folder now has a `MATHEMATICS.md`, linked near the beginning of
its README. These guides complement the operational explanations with derivations,
defined symbols, calculated examples, implementation-specific operator rules,
assumptions, and applications. The immune guide treats all four families
separately. A derivable identity, a deliberately chosen heuristic, and an observed
result are identified as different kinds of claims; equations do not imply a
universal convergence guarantee.

For example, the guides derive nutrient-mixing scale invariance, softmax and
cross-entropy gradients, expected affinity after bit mutation, the DCA example's
signal boundary, the exact Pareto front, covariance-path normalization, migrant
accounting, RPS exploitability, and random-search success probability. Primary
papers and versioned library sources are linked where algorithm definitions
or implementation variants need attribution.

The reviewed genetic, differential-evolution, neural-network, clonal, PSO, and ACO scripts
separate reusable functions from execution and keep their course models.
PSO now has historical memory, a single velocity proposal per move, feasible
time allocations, and cached objective scores. Both course Ant Colony examples
now share validated route construction, cached costs, and batch pheromone updates. The
[PSO mathematical guide](Particle-Swarm-Optimization/MATHEMATICS.md)
explains common PSO equations, a limited stability model, and the existing course
notebook's time-allocation objective and implementation limitations. Its known
allocation optimum is derived separately from any stochastic search result.

## Course content versus added material

The course syllabus contains the following algorithm sections. Their Python
transcriptions belong to the learner; supplemental examples do not replace them.

| Course section | Topic | Repository location / responsibility |
| --- | --- | --- |
| 2 | Genetic Algorithms | `Genetic-Algorithms`: course notebook and learner transcription |
| 3 | Differential Evolution | `Differential-Evolution`: course notebook and learner transcription |
| 4 | Artificial Neural Networks | `Artifitial-Neural-Networks`: course notebook and learner transcription |
| 5 | Clonal Selection Algorithm | `Clonal-Selection-Algorithm`: course notebook and learner transcription |
| 6 | Particle Swarm Optimization | `Particle-Swarm-Optimization`: reviewed learner transcription, tests, and mathematical guide |
| 7 | Ant Colony Optimization | `Ant-Colony-Optimization`: two reviewed course graphs, tests, and mathematical guide |

Introduction and final remarks are course sections 1 and 8, rather than additional
algorithm implementations. The four immune families listed in the clonal study
file do not imply that its notebook implements all four.

**Added outside the course:** the three `[Extra]` immune examples, NEAT,
Artificial Bee Colony, NSGA-II, CMA-ES, Genetic Programming, Island Model,
Colosseum Model, and Optimization Benchmarks. Islands organize populations;
the colosseum illustrates competitive evaluation; benchmarks teach experimental
comparison. These are not entirely new biological families. Each supplement
has a guide with equations and implementation limits.

## Start with the folder guides

| Folder | Problem explored | Main idea | Detailed guide |
| --- | --- | --- | --- |
| `Genetic-Algorithms` | Choose flights for a group traveling to Rome | Keep good schedules and combine or mutate their flight choices | [Genetic algorithms](Genetic-Algorithms/README.md) |
| `Differential-Evolution` | Choose amounts of five foods to approach target nutrient proportions | Use differences between numerical vectors to create new candidates | [Differential evolution](Differential-Evolution/README.md) |
| `Clonal-Selection-Algorithm` | Approximate a fixed digit image and explore immune-system algorithms | Select, clone, mutate, detect nonself, suppress similar nodes, or collect context signals | [Artificial immune systems](Clonal-Selection-Algorithm/README.md) |
| `Artifitial-Neural-Networks` | Classify handwritten digits from MNIST | Learn network weights from labeled images | [Artificial neural networks](Artifitial-Neural-Networks/README.md) |
| `Particle-Swarm-Optimization` | Allocate thirteen hours across six tasks | Synchronous swarm updates, historical memory, feasibility repair, and cached scores | [Particle Swarm Optimization](Particle-Swarm-Optimization/README.md) |
| `Ant-Colony-Optimization` | Find permitted routes from A to D or A to E | Construct paths using pheromone/distance probabilities and reinforce completed routes | [Ant Colony Optimization](Ant-Colony-Optimization/README.md) |
| `NEAT` | Evolve a network that solves XOR | Evolve neural-network weights and topology together | [NEAT](NEAT/README.md) |
| `Artificial-Bee-Colony` | Minimize a multimodal function and fit model parameters | Balance employed search, onlooker recruitment, and scout restarts | [Artificial Bee Colony](Artificial-Bee-Colony/README.md) |
| `NSGA-II` | Preserve tradeoffs between two conflicting objectives | Nondominated fronts and crowding-based elitist selection | [NSGA-II](NSGA-II/README.md) |
| `CMA-ES` | Search a tilted numerical valley | Adapt sampling mean, scale, and covariance | [CMA-ES](CMA-ES/README.md) |
| `Genetic-Programming` | Discover a formula from observations | Evolve expression trees using subtree operators | [Genetic programming](Genetic-Programming/README.md) |
| `Island-Model` | Evolve isolated bit-string populations and exchange 1 or 2 individuals | Local reproduction plus synchronous ring migration | [Island evolution](Island-Model/README.md) |
| `Colosseum-Model` | Evolve strategies through direct encounters | Round-robin competitive fitness, reproduction, and a knockout bracket | [Competitive colosseum](Colosseum-Model/README.md) |
| `Optimization-Benchmarks` | Compare bounded scalar optimizers fairly | Equal objective-call budgets, several seeds, random baseline | [Benchmark comparisons](Optimization-Benchmarks/README.md) |

The spelling `Artifitial-Neural-Networks` is the existing folder name and is
preserved so paths remain valid.

## What the files mean

- `.ipynb`: the course example, split into cells with intermediate output.
  Read or execute cells in order because later cells depend on earlier ones.
- `main.py`: the Python transcription or study file. These files are at different
  stages of completion; a notebook and its transcription are not necessarily identical.
- `[Extra]_..._main.py`: a standalone educational example added alongside the clonal notebook.
- `README.md` inside a folder: the explanation of its data, functions, parameters,
  output, and current limitations.
- `MATHEMATICS.md` inside a folder: detailed mathematical development, worked
  examples, assumptions, and correspondence to the implemented variant.
- `test_extra_algorithms.py`: automated checks for the three immune-system extras.

## Shared vocabulary

| Term | Meaning in these examples |
| --- | --- |
| Candidate / individual | One possible answer, such as a flight schedule or an image |
| Population | Several candidates explored together |
| Representation | How the answer is stored: integer choices, real quantities, or binary pixels |
| Objective / fitness | A score used to compare candidates; check whether smaller or larger is better |
| Selection | Choosing which candidates survive or reproduce |
| Mutation | Changing part of a candidate to explore another answer |
| Crossover | Combining parts of candidates |
| Generation / iteration | One repeated round of the search process |
| Hyperparameter | A setting chosen before a run, such as population size or mutation strength |

The flight and food examples minimize a cost or error. The clonal and immune
network examples maximize pixel matches. The neural network minimizes training
loss and reports classification accuracy. Negative selection and dendritic
cells report anomaly decisions or context scores instead of optimizing an image.

## How to study an example

1. Read its folder guide and identify the input and the expected output.
2. Follow how a single candidate is represented before reading the main loop.
3. Work through its scoring function with a small example.
4. Follow one iteration: what changes, what survives, and why?
5. Read the limitations before interpreting plots or scores.
6. Change one parameter at a time and compare the result.

Random search does not guarantee the best possible answer. A fixed random seed,
used in the extra examples, makes experiments repeatable in the same environment.

## Running the standalone immune examples

From the repository root, with Python 3.10 or newer:

```powershell
python "Clonal-Selection-Algorithm/[Extra]_negative_selection_main.py"
python "Clonal-Selection-Algorithm/[Extra]_immune_network_main.py"
python "Clonal-Selection-Algorithm/[Extra]_dendritic_cells_main.py"
python -B -m unittest discover -s Clonal-Selection-Algorithm -v
```

These three scripts use only the Python standard library. Quotes preserve the
literal filenames, including the brackets. Python 3.10 or newer is required for
their use of `zip(..., strict=True)`.

## Notebooks and transcription status

Use a notebook-capable editor, Jupyter, or Google Colab to open the course
notebooks. Their imports indicate the libraries they need:

| Topic | Libraries / inputs used by the example | Current Python transcription |
| --- | --- | --- |
| Genetic algorithms | Standard library and the included `flights.txt` | Reviewed indexing, bounded mutation, explicit loading, cached elite fitness, and regression tests |
| Differential evolution | Standard library; Matplotlib for optional plots | Reviewed donor selection, scoring, synchronous replacement, and regression tests; course mutation retained |
| Clonal selection | NumPy and Matplotlib; pinned local requirements | Completed transcription reviewed with regression tests, exact clones, and full 11 x 11 display |
| Particle swarm | Standard library; Matplotlib for optional plots | Reviewed objective, historical memory, single-velocity moves, feasible allocations, and regression tests |
| Ant colony | Standard library; two included graph definitions | Reviewed four- and five-node routes, graph validation, batch reinforcement, best-so-far archive, and regression tests |
| Neural networks | TensorFlow/Keras and NumPy; Matplotlib for plots, OpenCV for optional images | Portable, import-safe functions; preprocessing tested offline; full training requires a compatible TensorFlow environment |
| NEAT | Pinned `neat-python` dependency; built-in XOR cases | Executable standalone example with configuration and tests |
| Artificial Bee Colony | Standard library; built-in Rastrigin benchmark | Executable optimizer with ten tests and a worked line-fitting application |

The course dependencies are not pinned; NEAT separately pins `neat-python`.
Installing the imported libraries
alone does not resolve transcription errors or guarantee that older notebook APIs
match an installed version. Dataset loading may download MNIST; the single-image
neural-network example also expects an image that is not included here.

The folder guides describe current verification limits. Genetic and differential
searches have executable demos and regression tests; clonal selection retains
its reviewed behavior. Neural preprocessing is tested, but a fresh full MNIST
training run has not been performed here because TensorFlow is not installed.
PSO and both Ant Colony examples have also been reviewed and tested. The original
course notebooks are preserved; each folder explains the corrected Python variant.

## Reading the equations

The folder guides explain the equations beside the functions that use them.
They separate the general algorithm, the course variant, and known transcription
errors. Plain-text equations are included so they remain readable in editors
that do not render mathematical notation.

| Symbol | Read it as | Example |
| --- | --- | --- |
| `x[j]` or `x_j` | Coordinate j of candidate x | A food amount or a pixel |
| `sum_j a_j` / `Σ_j a_j` | Add one value for every j | Total ticket price |
| `abs(x)` / absolute value | Distance from zero | `abs(-3) = 3` |
| `min`, `max` | Smallest or largest value | Lowest cost, highest affinity |
| `argmin`, `argmax` | Index or candidate attaining that value | The class with the largest network output |
| `I(condition)` | 1 if the condition is true, otherwise 0 | Count matching pixels |
| `P(event)` | Probability of an event | Mutation chance `0.05` |
| `U(0,1)` | A uniform random draw between 0 and 1 | Compare with a mutation rate |
| `N(mu, sigma²)` | A normal distribution with mean mu and variance sigma² | Random weight perturbation |
| `t`, `t+1` | Current and next iteration | Updating a population or weight |
| `∂L/∂w` | How loss L changes locally with weight w | A gradient used in network training |

Probability and magnitude are different: mutation probability decides whether
a change happens; mutation strength decides how large it is when attempted.
A threshold is a decision boundary, not necessarily a learned parameter.

## Application areas for every approach

The table covers both course topics and supplements. Each application is a
possible problem formulation: the teaching examples do not already implement
all these uses. The Ant Colony examples implement restricted path construction,
rather than general delivery tours. The course/supplement distinction is listed above.

| Approach | Application areas | Concrete example: what is changed or learned? | What the application needs |
| --- | --- | --- | --- |
| [Genetic Algorithms](Genetic-Algorithms/README.md) | Logistics, production planning, workforce scheduling, engineering configuration | A chromosome assigns jobs to machines or employees to shifts; selection favors lower delays or costs while respecting availability. The course uses flight choices. | A discrete or mixed encoding, feasibility rules, a measurable objective, and crossover/mutation suited to that encoding. |
| [Differential Evolution](Differential-Evolution/README.md) | Simulation calibration, engineering design, parameter estimation, resource mixtures | A vector stores model coefficients or ingredient quantities; evaluation measures prediction error, design performance, or deviation from target proportions. | Real-valued parameters, meaningful bounds, a finite scalar objective, and explicit constraint handling. |
| [Artificial Neural Networks](Artifitial-Neural-Networks/README.md) | Computer vision, pattern recognition, forecasting, sensor-based prediction | Learn weights mapping an image to a digit class, as in MNIST. A different output layer and loss could map historical measurements to a numerical forecast. | Representative training data, separate validation/test data, preprocessing, and an architecture and loss matching the prediction task. |
| [Clonal Selection](Clonal-Selection-Algorithm/README.md) | Pattern matching, prototype search, engineering parameter optimization | Evolve a candidate template to maximize similarity to a target; alternatively, define affinity from a design's quality. The local example reconstructs one known binary image. | An encoding and affinity function, a cloning budget, mutation rules, and a clear distinction between matching a known target and classifying unseen inputs. |
| [Negative Selection](Clonal-Selection-Algorithm/README.md) | Equipment monitoring, sensor novelty detection, unusual network-event detection | Generate detectors that avoid stored normal patterns, then flag measurements recognized by those detectors. | Representative normal data, feature encoding, a matching radius, and evaluation of false alarms and missed anomalies. |
| [Immune Networks](Clonal-Selection-Algorithm/README.md) | Data clustering, prototype selection, diversity-preserving optimization | Suppress near-duplicate prototypes while retaining useful representatives. The local optimization variant keeps diverse candidate images; clustering needs its own data-driven affinity. | Similarity and suppression rules, a suitable objective or data affinity, and a variant matched to clustering or optimization. |
| [Dendritic Cell Algorithms](Clonal-Selection-Algorithm/README.md) | Event-stream monitoring, equipment diagnostics, contextual anomaly detection | Associate an event or device ID with danger/safety evidence accumulated over a time window, then report its mature-context fraction. | Meaningful contextual signals, antigen IDs, temporal ordering, migration thresholds, and an evaluated decision threshold. |
| [Particle Swarm Optimization](Particle-Swarm-Optimization/README.md) | Continuous resource allocation, controller tuning, simulation calibration, engineering design | Each particle stores allocated times or controller gains; personal and shared memories guide new parameter proposals. The course notebook allocates time across six tasks. | A numerical objective, continuous decision variables, feasibility handling, and position/velocity scales appropriate to their units. |
| [Ant Colony Optimization](Ant-Colony-Optimization/README.md) | Routing, delivery planning, network path selection, task sequencing | Construct a route one edge at a time; cost-dependent pheromone updates make components of successful routes more likely in later constructions. | A graph or constructive representation, valid transitions, route/sequence cost, and pheromone and evaporation rules. The local examples use explicit, acyclic edge-continuation rules. |
| [NEAT](NEAT/README.md) | Simulated robotics, game agents, adaptive controllers, neuroevolution research | Evolve the topology and weights of a network mapping observations to actions; a simulator supplies fitness from completed episodes. The local example instead evaluates XOR outputs. | Input/output definitions, comparable evaluation episodes, a fitness function, and a budget for evaluating many candidate networks. |
| [Artificial Bee Colony](Artificial-Bee-Colony/README.md) | Model fitting, process calibration, engineering design, bounded parameter search | A food source contains numerical model parameters; employed and onlooker search reduce fitting error, while scouts restart stagnant sources. | A bounded real-valued representation, a scalar cost, and source-count and abandonment settings suited to the evaluation budget. |
| [NSGA-II](NSGA-II/README.md) | Multiobjective engineering, transport planning, energy-system design, model selection | Return tradeoffs between cost and emissions, or prediction error and model size, instead of forcing a single preferred answer during search. | Multiple objective functions, feasible candidates, appropriate variation operators, and a later decision about which Pareto tradeoff to use. |
| [CMA-ES](CMA-ES/README.md) | Simulator calibration, controller tuning, numerical design, parameter fitting with interacting variables | Adapt a Gaussian search distribution over coefficients; covariance learns which parameter changes tend to work together. | Continuous parameters, a measurable cost, sensible scaling, an evaluation budget, and a separate constraint strategy if the task is bounded. The local implementation is unconstrained. |
| [Genetic Programming](Genetic-Programming/README.md) | Symbolic regression, interpretable empirical modeling, expression discovery, small program synthesis | Evolve an expression tree mapping inputs to observations, balancing prediction error against expression size. The local example recovers a polynomial from sample points. | A grammar of valid terminals/operators, defined execution semantics, fitness cases, complexity limits, and held-out evaluation. Program synthesis needs a grammar beyond this arithmetic example. |
| [Island Model](Island-Model/README.md) | Distributed evolutionary search, population-diversity studies, expensive optimization experiments | Run several local populations for the same task and periodically copy selected individuals between them. This can organize scheduling, design, or other evolutionary searches. | An underlying optimizer, a migration graph, an exchange interval, migrant/replacement policies, and actual parallel execution if runtime speedup is a goal. |
| [Colosseum Model](Colosseum-Model/README.md) | Game-strategy evolution, competitive-agent research, opponent-based controller evaluation | Strategies reproduce according to results against other strategies; league and knockout formats expose how opponent selection changes the winner. | A duel evaluator, opponent sampling, scoring rules, reproduction, and an independent robustness measure. "Colosseum" is this project's teaching name, not a standardized optimizer. |
| [Optimization Benchmarks](Optimization-Benchmarks/README.md) | Experimental algorithm comparison, optimizer selection for a defined task, reproducible research | Compare outcomes across seeds using equal objective-call budgets, shared domains, and a random-search baseline; inspect median error, spread, and success rate. | Comparable problem definitions, controlled budgets, several runs, recorded settings, and task-relevant quality criteria. This is an evaluation workflow rather than another optimizer. |

### Relating the areas to the kind of problem

For **scheduling and logistics**, represent an assignment or sequence explicitly:
genetic algorithms can combine candidate plans, while ant methods construct
solutions through valid choices on a graph. A continuous method such as PSO does
not automatically turn a vector of real numbers into a valid route or timetable.

For **engineering and calibration**, DE, ABC, PSO, and CMA-ES can search numerical
settings when a simulator or experiment returns a cost. The choice depends on
constraints, variable interactions, evaluation expense, and observed performance
on the actual task. NSGA-II addresses a different requirement: keeping several
conflicting objectives visible rather than reducing everything to one cost.

For **prediction and monitoring**, neural networks learn input/output relations;
negative selection identifies nonself relative to normal examples; dendritic
cells aggregate designed context signals. An immune-network clustering variant
organizes representative patterns. These require different evidence: held-out
prediction error, anomaly false-alarm/miss rates, or useful cluster/prototype
structure. They are not interchangeable because they share pattern-like inputs.

For **behavior and interpretable models**, NEAT evolves network structure, GP
evolves executable expressions, and the colosseum evaluates behavior through
competition. Islands can organize an evolutionary search, and benchmarks can
evaluate it. Neither islands nor the benchmark workflow supplies the task's
fitness function by itself.

Moving an example into one of these areas requires defining its real inputs,
outputs, units, constraints, and evaluation criteria. The folder guides describe
the implemented teaching tasks and their limits; application examples here do
not imply that one method is universally the best choice for an area.

## Comparing learning and search

The flight, food, clonal, immune-network, NEAT, and bee-colony examples evaluate candidate
answers repeatedly. Most do not learn from a training dataset in the same sense
as MNIST classification. NEAT in this repository uses all four XOR cases as its
fitness task; it has no held-out generalization experiment.

The important questions are: what is being changed, which score rewards it,
and what evidence shows that the result works outside the specific search?
For an optimizer, report score and constraints. For a classifier, report held-out
error. For an anomaly detector, measure false alarms and missed anomalies.

## Run the NEAT example

From the repository root:

```powershell
python -m pip install -r NEAT/requirements.txt
python NEAT/main.py
python -B -m unittest discover -s NEAT -v
```

Use the NEAT folder guide for the XOR equations, the configuration reference,
the evolution steps, and the meaning of the printed genome.

## Run the Artificial Bee Colony example

From the repository root, with no additional dependencies:

```powershell
python Artificial-Bee-Colony/main.py
python -B -m unittest discover -s Artificial-Bee-Colony -v
```

The [bee-colony guide](Artificial-Bee-Colony/README.md) explains the equations,
each phase, a complete cycle, parameter effects, recorded multi-seed results,
and how the same optimizer can fit a straight line. The reviewed course PSO is
available in its own folder, alongside the two reviewed course Ant Colony examples.

## Suggested route through the supplements

After the course genetic example, read the island model to see the same ideas
inside separate populations, then follow migration IDs into the next generation.
The colosseum contrasts an absolute objective with fitness determined by matches
against peers, including cases where league and bracket winners differ.
Read NSGA-II for conflicting objectives, CMA-ES for correlated numerical steps,
and genetic programming for expressions as genomes. NEAT shows another way to
evolve structure. The benchmark folder demonstrates why success on a single
function does not establish general superiority.

Each supplemental guide states whether the implementation follows the general
algorithm directly or chooses simplified operators, numerical safeguards, and
stopping policies. Recorded results describe checked runs, not universal guarantees.

## Run the reviewed examples and supplemental tests

The supplements use NumPy and NEAT-Python where indicated. The reviewed clonal
transcription also uses Matplotlib, and its tests check plots headlessly.
Install the pinned versions in a Python 3.11+ environment if needed:

```powershell
python -m pip install -r Clonal-Selection-Algorithm/requirements.txt -r NEAT/requirements.txt
python -B run_tests.py
```

The runner executes each folder's suite in a separate process, avoiding clashes
between independent module names. It includes the reviewed genetic, differential,
neural-preprocessing, clonal, PSO, and Ant Colony tests. Neural model training is smoke-tested only
when TensorFlow is installed; otherwise that test is explicitly skipped. Tests do
not launch a full MNIST download/training run or rewrite the learner's files.

## Run the reviewed course PSO

```powershell
python Particle-Swarm-Optimization/main.py --no-plot
python -B -m unittest discover -s Particle-Swarm-Optimization -v
```

The [PSO guide](Particle-Swarm-Optimization/README.md) explains each state field,
the thirteen-hour feasibility rule, corrected historical memory, and the known
model optimum. Omit `--no-plot` to display the archived-best curve.

## Run the reviewed course Ant Colony examples

```powershell
python Ant-Colony-Optimization/main.py
python Ant-Colony-Optimization/five_nodes_problem.py
python -B -m unittest discover -s Ant-Colony-Optimization -v
```

The [ACO guide](Ant-Colony-Optimization/README.md) describes both graph formats,
validated transitions, pheromone feedback, and the archived best route. Its
[mathematical guide](Ant-Colony-Optimization/MATHEMATICS.md) derives selection
probabilities, path likelihoods, evaporation, deposits, and the exact reference
minima: 16 for A -> B -> D, and 15 for A -> B -> D -> E. These are course examples;
the shared engine and tests support them without changing the original notebooks.

## Run the competitive colosseum

```powershell
python Colosseum-Model/main.py
```

The [colosseum guide](Colosseum-Model/README.md) explains policies, payoff
equations, league points, parent selection, reproduction, byes and tie lotteries,
and why a tournament winner is not necessarily universally strongest. It is
supplemental material and uses only the Python standard library.
