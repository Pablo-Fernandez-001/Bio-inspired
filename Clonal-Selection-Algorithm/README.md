# Artificial Immune Systems

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: clonal selection is course section 5. The three `[Extra]` scripts are
supplements added outside the course and are not implemented by its notebook.**

[Back to the project guide](../README.md)

This folder starts with clonal selection and adds examples of three other
immune-inspired algorithm families. All four use biological ideas, but they
answer different computational questions.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Clonal-Selection-Algorithm/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Files and status

| File | Purpose |
| --- | --- |
| [main.py](main.py) | Reviewed course transcription: clonal search, exact clone allocation, complete image display, and affinity history |
| [Clonal selection notebook](%5BENG%5D_Bioinspired_Artificial_Intelligence_Algorithm_CSA_Digit_Recognition.ipynb) | Course example: evolve a binary pattern toward a fixed digit 8 |
| [Negative selection](%5BExtra%5D_negative_selection_main.py) | Generate detectors that avoid known self patterns |
| [Immune network](%5BExtra%5D_immune_network_main.py) | Evolve patterns while suppressing overly similar antibodies |
| [Dendritic cells](%5BExtra%5D_dendritic_cells_main.py) | Accumulate context signals and report mature-context scores |
| [Clonal tests](test_clonal.py) | Regression checks for the reviewed course implementation, including image rendering |
| [Extra tests](test_extra_algorithms.py) | Checks the three supplemental implementations |
| [requirements.txt](requirements.txt) | Pins NumPy and Matplotlib for the reviewed script and its plotting tests |

The extra scripts are educational adaptations, not transcriptions of additional
algorithms contained in the notebook.

## Shared representation and vocabulary

The reference `number` is an 11 x 11 binary image of an 8, stored as 121 values.
`0` and `1` represent the two pixel states. The extras write the rows as strings
and flatten them into a list; the resulting pattern matches the notebook.

| Term | Computational meaning |
| --- | --- |
| Antigen | The target pattern in clonal selection; an observed item's identifier in the DCA |
| Antibody | A candidate binary pattern in the clonal, negative-selection, and network examples |
| Affinity | Number of matching pixels in the clonal and network examples |
| Hamming distance | Number of positions where two binary patterns differ |
| Clone | A copy explored through mutation |
| Self / nonself | Known normal patterns / patterns outside the modeled normal set |
| Memory | The retained antibody patterns in the network example |

For example, `[0, 1, 0, 1]` and `[0, 1, 1, 1]` have distance `1` and affinity `3`.
For the full image, `affinity = 121 - distance`. High affinity is desirable when
approximating the target, but negative selection discards detectors that are too
close to known self patterns.

## 1. Clonal selection: approximate the target

The notebook asks: **can a population of random images evolve toward this 8?**
It already knows the target and compares every candidate against it. This is
pattern optimization, not a trained classifier that distinguishes digits 0–9.

Follow the functions in this order:

1. `antibody()` creates a random 121-bit candidate.
2. `population(quant)` creates several candidates.
3. `affinity(antibody, antigen)` counts matching pixels.
4. `affin_antibodies()` associates each candidate with its score.
5. `selected()` in the reviewed script (`selec()` in the notebook) keeps the highest scores.
6. `cloning()` allocates more copies to higher-affinity selected antibodies.
7. `hypermutation()` flips bits with a probability based on affinity.
8. The final loop fills remaining population slots with random antibodies and repeats.

The notebook uses:

```text
mutation probability = (1 - affinity / 121) * factor
```

A weak candidate changes more; a strong candidate changes less, preserving more
of the pattern that already matches. At affinity 121, this formula gives zero
mutation. The final notebook loop starts with 30 candidates, selects 4, requests
25 clones, uses factor `0.1`, and repeats 100 times. Rounded clone allocations
can change the exact number of copies produced.

### Reading the notebook output

An affinity of `110/121` means 110 matching positions, not 110 correct digit
classifications. The notebook prints and plots `pop[0]` after mutation. That
candidate is not necessarily the best member of the new population, and the
notebook does not explicitly preserve the best parent. Its curve can decrease.

The notebook's image-building loop also omits the last row because of its stopping
condition. The search still compares all 121 bits. NumPy and Matplotlib are used
for display; neither is required by the three standalone extras.

### The reviewed Python implementation

The notebook remains unchanged as course reference. The completed transcription
keeps the same binary representation, affinity, proportional cloning, inverse-
affinity hypermutation, and replacement by clones plus random newcomers.
The changes below fix behavior or make the reported output accurate:

| Issue in the transcription / notebook | Reviewed behavior |
| --- | --- |
| Import executes experiments, prints, and opens plots | Functions are importable; only the guarded `main()` starts a demo |
| The image loop stops before the eleventh row | `antibody_image()` checks 121 pixels and reshapes all of them into `(11,11)` |
| `pop[0]` is reported as the best after mutation | Every new population is scored before reporting its true maximum |
| A good candidate can disappear during replacement | A separate reporting archive copies the best observed pattern |
| Each allocation is independently rounded | Largest-remainder allocation produces exactly the requested number of clones |
| All selected affinities can sum to zero | Allocate equally instead of dividing by zero |
| Clones share their parent's pixel list | Each clone owns an independent copy |
| `random_draw <= rate` can flip at rate 0 when the draw is 0 | Use strict `<`, so zero mutation probability is respected |
| Invalid sizes, lengths, or factors are not checked | Reject inconsistent run settings and unequal affinity inputs clearly |

The archive does not participate in selection or replacement: no elite is
inserted automatically. The current population's best can decrease. The archived
best cannot decrease, because it records the strongest candidate already seen.
Both are shown with separate labels instead of silently changing the algorithm.

### Exact clone allocation, step by step

For selected integer affinities `A_i`, request C, and `S=sum_i A_i > 0`:

```text
base_i = floor(C*A_i/S)
remainder_i = (C*A_i) mod S
leftover = C-sum_i base_i
```

Start with the base allocations, then give one extra clone to each of the
`leftover` largest remainders. Equal remainders keep selection order. Using
integer `divmod()` gives quotient and remainder without floating-point rounding.

For four equal scores and C=2, independent `round(0.5)` would give four zeros
in Python. The reviewed allocation is `[1,1,0,0]`, totaling exactly two. With
scores `[90,60]` and C=10, the result is still `[6,4]`. If S=0, divide C equally
and distribute the remainder in selection order. A smaller clone budget can
leave some selected antibodies with no clones; that is explicit, not a lost count.

### Running the reviewed script

From the repository root, install its checked dependencies in your environment:

```powershell
python -m pip install -r Clonal-Selection-Algorithm/requirements.txt
python Clonal-Selection-Algorithm/main.py
```

The pinned scientific-library versions require Python 3.11 or newer;
the checked run used Python 3.14.3. The default demo fixes seed 7, prints progress
every ten generations, then displays the target, the best archived image, and
two affinity histories. It shows the figures once after the search rather than
opening a new blocking window after each generation.

For a terminal or a machine without graphical display:

```powershell
python Clonal-Selection-Algorithm/main.py --no-plot
python -B -m unittest discover -s Clonal-Selection-Algorithm -v
```

`--no-plot` skips Matplotlib display; NumPy is still used for the printed image.
The tests use the noninteractive Agg backend and verify image dimensions and
plotted data structures. They do not verify a desktop window manager visually.

### Parameters, history, and interpreting results

`run_algorithm(generations=100, population_size=30, selected_count=4,
clone_count=25, factor=0.1)` returns:

- `population`: the final 30 candidate pixel lists under the defaults.
- `best`: a copied best-observed pattern, which need not belong to the final population.
- `history`: an initial record and one per generation, each containing
  `generation`, `current_best`, and `best_so_far`.

With the default clone request, each generation contains exactly 25 mutated
clones and 5 random newcomers. The selected count and clone count must fit
the population size, and the mutation factor must be in `[0,1]`. A larger
factor produces more expected flips for a given affinity; it is not a direct
per-bit probability on its own.

The functions retain the course's use of Python's global `random` generator.
For a repeatable imported experiment, call `random.seed(7)` before
`run_algorithm()`. Importing the module itself does not seed or consume randomness.

In the checked run, initial best affinity was 71/121 and a perfect 121/121
pattern was present by generation 90. This is one reproducible result for the
checked environment, not a guarantee for other seeds or settings. A score of
121 measures pixel agreement with this supplied 8, not held-out digit accuracy.

## 2. Negative selection: detect nonself

This example asks: **does an observation match a detector that was trained to
avoid the known normal pattern?**

`generate_detectors()` starts with random binary candidates. It rejects any
candidate within the chosen Hamming radius of any training self pattern. The
survivors are detectors. `is_anomaly()` then raises an alarm if an observation
falls within that same radius of at least one detector.

The radius is measured in differing pixels, not a percentage or a distance from
the target during prediction. Training and detection should use the same radius.
For example, with radius `2`, a detector must differ from every self pattern in
at least three positions; later, observations differing from that detector in at
most two positions trigger it.

| Parameter | Default | Why it exists |
| --- | --- | --- |
| `quant` | `80` | Requested number of distinct detectors |
| `radius` | `55` | Defines which patterns a detector recognizes |
| `max_attempts` | `10000` | Stops an unsuccessful detector search from running forever |

The demo trains only on the clean 8. With seed `7`, it reports no alarm for the
original and alarms for the three altered/random examples, including the 8 with
only three flipped pixels. Nearby unseen patterns are not guaranteed protection.
Conversely, no alarm does not prove that an observation is normal: random
detectors leave coverage gaps. More detectors and a different radius change
coverage and the difficulty of generating a valid detector set.

This is an educational Hamming-distance adaptation of negative selection. It
does not clone or optimize its detectors toward the 8.

## 3. Immune network: optimize while limiting redundancy

This example asks: **can candidates approach the 8 while the retained network
avoids storing nearly identical patterns?**

`run_network()` begins with 30 random antibodies. Each candidate produces 8
independently mutated copies. The best member of the parent-and-clones group
survives. Keeping the parent prevents mutation from destroying a good answer.

`suppress()` then sorts candidates by target affinity and keeps a candidate only
if its distance from every retained node is greater than `3`. This comparison
between antibodies is the network-specific step: two nearly identical nodes
are redundant even if both fit the target well.

At most 25 memory nodes survive; 5 random newcomers are added for the next
generation. Suppression can leave fewer than 25, so 30 is an upper population
size rather than a guaranteed size for every generation.

The mutation rate is:

```text
max(1 / image_length, (1 - affinity / image_length) * 0.2)
```

The lower limit keeps mutations possible even near a perfect match. It is a
per-pixel probability, so it does not guarantee exactly one change. The demo
runs 100 generations and prints progress every 10, followed by the best image
using `#` and `.`. Its retained best score cannot decrease because the best parent
is considered before suppression and processed first.

This binary single-target example is inspired by opt-aiNet. It is not a complete
implementation of the original aiNet clustering method or a neural network.

## 4. Dendritic cells: collect evidence before assigning context

This example asks: **were observations collected in a mostly dangerous or safe
signal context?** Antigen IDs track which observations receive votes; the DCA
itself does not compare image pixels.

For demonstration, `signals()` first creates synthetic signals from distance to
the reference 8. If `difference` is the fraction of changed pixels:

| Signal | Demo formula | Interpretation |
| --- | --- | --- |
| PAMP | `max(0, 2 * difference - 1)` | Strong danger evidence; positive only above 50% differences |
| Danger | `difference` | More alteration means more danger evidence |
| Safe | `1 - difference` | More agreement means more safety evidence |

These formulas already encode what counts as normal in this demo. Its results
do not establish independent learning from raw images.

### What a cell stores

`new_cell()` creates a dictionary containing:

- `threshold`: a random migration limit between 3 and 10, giving cells different
  collection-window lengths.
- `csm`: the accumulated costimulatory signal, acting as a collection clock.
- `mature`: accumulated evidence for a dangerous context.
- `semi`: accumulated evidence for a safe context.
- `antigens`: the observed IDs collected during that window, including repetitions.

For each observation, all 10 demo cells update their totals:

```text
csm    += 2 * PAMP + danger + 2 * safe
mature += 2 * PAMP + danger - 3 * safe
semi   += 3 * safe
```

Safe signals advance the clock too, so a cell can finish collecting in a normal
context. Safety lowers mature evidence and raises semimature evidence. These
weights are teaching choices, not learned parameters.

When `csm >= threshold`, `present()` gives every collected observation a vote:
`1` if `mature > semi`, otherwise `0`. A new cell replaces the migrated one.
At the end of this finite demo, remaining cells also present their observations;
a continuous stream could instead let them wait for their thresholds.

### Understanding MCAV

The final score for each antigen ID is:

```text
MCAV = mature presentations / total presentations
```

MCAV means mature context antigen value. A score above `0.5` is labeled anomalous
in this demo: most presentations occurred in a mature context. A score of `0.8`
means 80% of its presentations were mature; it is not a calibrated 80% probability
of being an anomaly.

The demo repeats each sample 20 times in consecutive blocks. Cells can collect
across block boundaries, so different antigen IDs can share a context. Ordering,
signal design, and migration thresholds can all affect the final scores.

## Run and verify the extras

From the repository root, using Python 3.10 or newer:

```powershell
python "Clonal-Selection-Algorithm/[Extra]_negative_selection_main.py"
python "Clonal-Selection-Algorithm/[Extra]_immune_network_main.py"
python "Clonal-Selection-Algorithm/[Extra]_dendritic_cells_main.py"
python -B -m unittest discover -s Clonal-Selection-Algorithm -v
```

The extras use only the standard library and fix the random seed at `7` inside
their demos. Their six tests check self protection, detector search limits, network
suppression and improvement, and safe/dangerous dendritic contexts. They do not
establish general digit recognition performance. Full folder discovery also runs
the nine clonal regression tests, requiring NumPy and Matplotlib; to run only
the standard-library extras use `-p test_extra_algorithms.py` in the discovery command.

## Equation reference: from a pixel to a decision

### Distance, affinity, and binary mutation

For binary patterns `a` and `b` of equal length `L`:

```text
d(a,b) = sum_(j=1..L) I(a_j != b_j)
A(a,b) = sum_(j=1..L) I(a_j == b_j) = L - d(a,b)
mutated_bit = 1 - bit if U < mutation_probability, otherwise bit
```

`I` is 1 when its condition is true. Boolean results contribute 1 or 0 to
Python's `sum()`. `zip(..., strict=True)` in the extras rejects unequal lengths
instead of silently ignoring unmatched pixels. A new mutated list preserves
the original candidate.

If `L=121` and 11 pixels differ, `d=11`, `A=110`, and normalized affinity is
`110/121=0.9091`. Distance and affinity encode the same comparisons with opposite
directions: minimize distance or maximize affinity.

### Clonal allocation and mutation strength

For selected antibodies indexed by `i`, total clone request `C`, affinity `A_i`,
and mutation factor `f`, the notebook uses:

```text
clones_i = round(C * A_i / sum_k A_k)
p_i = (1 - A_i/L)*f
expected flipped pixels per clone = L*p_i
```

With affinities `[90,60]` and `C=10`, the allocation is `[6,4]`. Affinity
`110/121` and factor `0.1` give `p=0.00909` per pixel, or 1.1 expected flips.
Expectation does not mean every clone changes exactly that many pixels.
Independently mutating `L` bits gives probability `(1-p)^L` of no changes.

Independent rounding means clone counts need not sum to exactly `C`, and a zero
sum of selected affinities would make the allocation undefined. These are
properties of the formula, not special biological rules. The final notebook
fills remaining population slots with random candidates to reintroduce variety.
The reviewed `main.py` retains the mutation formula but replaces rounded clone
allocation with the exact-budget method explained above.

### Negative selection as a set rule

Let `S` be the training self set, `r` the radius, and `D` the accepted detectors:

```text
accept candidate d if: for every s in S, distance(d,s) > r
alarm(x) = I(there exists d in D with distance(x,d) <= r)
```

For a four-bit example, self `0000`, radius `1`, and detector candidate `1110`,
distance is 3, so the candidate survives. Observation `1100` is one bit from
that detector and triggers it; the original `0000` remains three bits away.

The detector radius is its recognition region. Rejecting a detector whose
center recognizes a training self pattern protects that exact training point,
but does not protect every possible variation of it. Generation can also fail
if the self set and radius leave too few distinct candidates.

If a detector candidate passes with probability `q`, obtaining `K` detectors
would take roughly `K/q` attempts under a simple independent approximation.
Duplicates make that approximation less accurate. The finite attempt budget
exists because `q` can be tiny or zero.

### Network suppression and its different mutation floor

For the network's selected representatives, sort by decreasing affinity and
greedily retain a candidate only when it is far enough from every retained node:

```text
keep a if: distance(a,m) > suppression_radius for every retained m
p(a) = max(1/L, (1 - A(a,target)/L)*0.2)
```

At `A=110`, the second term is about `0.01818`, so expected changes are `2.2`.
At `A=120`, the floor `1/121` dominates, giving one expected change. Even a
perfect candidate can generate changed clones, but the unchanged parent remains
eligible. Keeping the highest-affinity parent first prevents the best retained
score from declining.

Suppression radius 3 means retained nodes differ by at least four pixels. It
does not require different digit classes or guarantee maximal diversity. The
greedy procedure can also depend on tie order among equal-affinity candidates.

## Dendritic equations worked through numerically

Let `P`, `D`, and `S` denote PAMP, danger, and safe signals, and let a cell's
running totals at time `t` be `C_t`, `M_t`, and `Q_t`:

```text
C_(t+1) = C_t + 2P + D + 2S
M_(t+1) = M_t + 2P + D - 3S
Q_(t+1) = Q_t + 3S
migrate when C_(t+1) >= threshold
context = I(M > Q)
MCAV(id) = sum of mature votes for id / total votes for id
```

`Q` denotes the semimature total here to avoid confusing it with the safe input
`S`. `M` can be negative: it is evidence accumulated using signed weights, not
a probability. `C` is a separate clock; it does not decide normal versus anomalous.

Suppose one cell has threshold 5 and receives clean-8 signals `(0,0,1)`.
Each observation adds `(2,-3,3)` to `(C,M,Q)`. After three observations its
totals are `(6,-9,9)`. It migrates and assigns context 0 to all three IDs.

For fully inverted signals `(1,1,0)`, each observation adds `(3,3,0)`.
After two observations the totals are `(6,6,0)`: it migrates with context 1.
With 8 mature presentations out of 10 for an ID, `MCAV=0.8` and the demo's
threshold `0.5` marks it anomalous.

Different cells have different thresholds but receive the same stream here.
Their votes are correlated; ten cells do not mean ten independent measurements.
A cell spanning safe and dangerous blocks assigns its combined context to
both, explaining scores slightly above 0 or below 1 near transitions.

## Where each immune approach applies

| Approach | Example practical formulation | What changes from this demo |
| --- | --- | --- |
| Clonal selection | Search for a useful prototype or parameter vector | Replace image affinity with a task-specific objective and valid mutations |
| Negative selection | Detect sensor patterns outside normal operation | Build self data from representative normal operation and choose a meaningful metric |
| Immune network | Keep a compact, varied set of prototypes | Use several input patterns and evaluate coverage as well as redundancy |
| Dendritic cells | Associate event types with a dangerous operating context | Provide meaningful measured signals, IDs, sampling windows, and labels for evaluation |

For example, a DCA experiment could identify an event source by its ID while
separate measured activity indicators provide danger and safety context. Those
signals must be justified and tested, rather than declaring every unusual
event dangerous by construction. The distance-based adapter in this repository
is deliberately simple so the accumulation mechanics are visible.

For anomaly detection, evaluate both false positives (normal observations
flagged) and false negatives (anomalies missed). For optimization, evaluate final
score, stability across seeds, and work performed. Sharing an immune analogy
does not make these performance criteria interchangeable.

## Python constructs used in the examples

| Construct | Meaning here | Why it matters |
| --- | --- | --- |
| `number[:]` | Copy the pixel list | Test mutations cannot alter the reference |
| `1 - bit` | Swap a binary 0 or 1 | Implements a bit flip |
| `random.sample(..., 3)` | Pick three distinct positions | Exactly three pixels are selected for the test change |
| `random.seed(7)` | Set the pseudorandom starting state | Makes the demo reproducible in the same environment |
| `all(...)` | Every condition must hold | Check distance from every self pattern or retained node |
| `any(...)` | At least one condition must hold | One detector can raise an alarm |
| `sorted(..., reverse=True)` | Highest score first | Selection and suppression preserve stronger candidates first |
| `setdefault(id, [0,0])` | Create counters only if the ID is new | Accumulate votes over repeated observations |
| `*signals(...)` | Unpack three returned values into a tuple | Build `(id, PAMP, danger, safe)` stream records |
| `if __name__ == '__main__'` | Run only during direct execution | Importing the functions for tests does not launch the demo |

## Original sources and adaptation boundaries

The professional cleanup retains the same clonal functions, bit sequence,
selection/clone/mutation rules, archive, and seeded search trajectory. Score
lists are carried into the next generation instead of recomputing affinities
for unchanged candidates; a linear maximum replaces sorting when only one best
candidate is needed. Existing regression tests pass, and the complete seed-7
result was compared with the pre-cleanup result, including population and history.

The mechanisms are introduced in [negative selection by Forrest and colleagues](https://www.cs.unm.edu/~forrest/publications/virus.pdf),
[immune networks by de Castro and von Zuben](https://doi.org/10.1142/S1469026801000238),
and [dendritic cells by Greensmith, Aickelin, and Cayzer](https://doi.org/10.1007/11536444_12).
The local scripts and notebook determine the exact formulas explained above.
In particular, the binary network, Hamming matching, and synthetic DCA adapter
are teaching choices; the references do not establish the performance of these
adaptations.
