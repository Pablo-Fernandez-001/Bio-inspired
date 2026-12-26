# Evolutionary Colosseum: Direct Competition Between Individuals

**Mathematical development:** [Derivations, worked calculations, and assumptions](MATHEMATICS.md). Read alongside this guide for the origin of each objective and search rule, its connection to the implementation, and its application limits. Prerequisites: [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md).

**Origin: supplemental material, outside the course syllabus.**
[Back to the project guide](../README.md)

"Colosseum" is this repository's teaching name, not a standardized optimizer.
Individuals compete head-to-head; league rankings determine which strategies
reproduce. A final knockout makes encounters and elimination visible.

## Independent version from scratch

For a version that exposes the algorithm using only Python's standard library,
read [the from-scratch guide](from_scratch/README.md) and run
`python -S -B Colosseum-Model/from_scratch/main.py` from the repository root.
The subfolder contains its own implementation; it does not import this folder's
algorithm. The current implementation and original notebooks, where present,
remain available for comparison. Its guide explains provenance, equations,
changes from the original, and verification limits. No pip installation is needed.

## Run and files

```powershell
python Colosseum-Model/main.py
python -B -m unittest discover -s Colosseum-Model -v
```

[main.py](main.py) implements policies, duels, league scoring, reproduction,
evolution, and a final bracket. [test_colosseum.py](test_colosseum.py) checks
payoffs, rankings, budget preservation, ancestry, draws, byes, repeatability,
and independent diagnostics. No third-party dependencies are required.

## 1. Three mechanisms to distinguish

| Mechanism | What it decides | Example |
| --- | --- | --- |
| Tournament selection | Which already-scored candidates parent children | Sample three bit strings and take the largest OneMax score |
| Competitive evaluation | How a candidate performs against peers | Score a strategy through encounters with current rivals |
| Island model | Which populations remain separate and exchange members | Reproduce locally, then copy migrants around a ring |

The island example already uses tournament selection, but its bit-count score
does not depend on its rivals. Here a fighter's league fitness can change when
opponents change, even if its genome remains identical. All fighters share one
population; no migration is implemented.

This belongs to single-population competitive evolution. The term competitive
coevolution is also used in the wider literature, with some authors reserving
it for multiple interacting populations. This example is not a complete
implementation of a particular published coevolution system.

## 2. Genome: a mixed Rock/Paper/Scissors policy

A fighter has three nonnegative integer counts, in the fixed order
`[Rock, Paper, Scissors]`, with token total T. Default T is 12. Its policy is:

```text
p_j = count_j / T
p_R+p_P+p_S = 1
```

`[6,3,3]` represents `[0.5,0.25,0.25]`. `[12,0,0]` always plays Rock;
`[4,4,4]` is uniform. Tokens allocate action probability; they are not health
or resources consumed during matches. Every policy in a run has the same total.

Initialization includes the three pure policies and fills the other slots by
randomly allocating tokens. Their presence exposes the competitive cycle from
the first league.

## 3. Duel equation

Rows are the first policy's action, columns the rival's action:

```text
                rival R    rival P    rival S
first R            0         -1         +1
first P           +1          0         -1
first S           -1         +1          0
```

For probability vectors a,b and this matrix M:

```text
u(a,b) = sum_i sum_j a_i*M_ij*b_j = a^T M b
```

The result is expected payoff to the first fighter. Positive favors the first,
negative favors the second. It satisfies `u(a,b)=-u(b,a)` and `u(a,a)=0`.
The game assumes independent simultaneous action draws; the program calculates
the expectation instead of sampling one possibly lucky hand.

For `[6,3,3]` against `[2,8,2]`, the action contributions are:

```text
Rock:     (1/2)*(-2/3+1/6) = -1/4
Paper:    (1/4)*(1/6-1/6)  = 0
Scissors: (1/4)*(-1/6+2/3) = 1/8
total = -1/8 = -0.125
```

The second fighter wins that expected-payoff encounter. Values with absolute
magnitude at most `1e-12` are treated as draws to avoid roundoff deciding them.

## 4. Round-robin league and relative fitness

Every unordered pair fights once, with no self-matches:

```text
win: 3 league points; draw: 1 point each; loss: 0 points
points_i = 3*wins_i + draws_i
matches_per_league = N*(N-1)/2
```

With 12 fighters, each faces 11 opponents and 66 matches are played. The
standings use points first, total expected payoff second, and ID as a final
deterministic tie-breaker. ID order is not an ability metric.

In a league of pure Rock, Paper, and Scissors, everyone wins once and loses
once, giving 3 points each. Rock defeats Scissors, Scissors defeats Paper,
and Paper defeats Rock. This nontransitivity prevents a universal ranking.

Match points differ from expected payoff: any positive expected advantage,
however small, earns the same 3 points. Choosing a different fitness definition
would change selection pressure.

## 5. Reproduction

After scoring, copy the two best-ranked fighters unchanged. The top half of
the league, with a minimum pool of two, supplies parents drawn uniformly with
replacement. The same fighter can be drawn twice. Selection uses league ranking
only, not the exploitability diagnostic described below.

### Token-wise recombination

For equal-budget parents A,B, sample T child tokens with probabilities:

```text
q_j = (A_j+B_j)/(2*T)
child_counts ~ Multinomial(T,q)
expected child_count_j = (A_j+B_j)/2
```

Parents `[8,2,2]` and `[2,8,2]` have expected child counts `[5,5,2]`, but each
sampled child can differ. The implementation draws T weighted actions and counts
them. This is a local recombination rule, not bit-string one-point crossover.

### Mutation

With probability 0.4 per child, transfer one token from a nonempty action to
another. For example, `[5,5,2]` can become `[4,5,3]`. This preserves the total
and nonnegativity, including when a parent or child starts as a pure policy.
Source actions are chosen uniformly among nonempty actions.

The child stores an ID, genome, and parental IDs. The trace records its
pre-mutation allocation, any source/destination transfer, and final counts.
Parent lists remain unchanged.

## 6. Repeated competitive evolution

`run(population_size=12, generations=20, tokens=12, seed=7)` performs an initial
league and then 20 reproduction-and-evaluation rounds. Population must be at
least 3 and all counts positive integers. A local random generator makes runs
repeatable in the same environment.

```text
initial population -> all-pairs league -> standings -> select parents
                   -> elites and new children -> new league -> repeat
```

Each new league reevaluates elites against changed rivals. Their old genomes
survive, but their points need not improve or remain fixed. Evolution can chase
counters cyclically rather than converge to a universally dominant fighter.

For G reproduction rounds, total league matches are
`(G+1)*N*(N-1)/2`, giving 1,386 with defaults. This excludes diagnostic policy
comparisons and the separate final knockout.

## 7. Knockout bracket

Shuffle the final population once, pair adjacent fighters, advance winners,
and repeat. An odd unpaired entrant receives a logged bye. Expected-payoff
draws use a logged 50/50 lottery, not a claim that the chosen fighter is better.

There are N-1 played elimination matches: 11 for 12 entrants. Bye log entries
are additional and do not count as played matches. A separate random stream
controls the bracket, leaving the evolutionary run unchanged if reporting
pairings are altered.

Bracket outcome depends on pairings and draw lotteries. The program reports
both league and knockout champions because they answer different questions.

## 8. Independent check: exploitability

The external diagnostic is worst-case expected vulnerability:

```text
exploitability(a) = max(0, -min_b u(a,b))
```

Payoff is linear in the rival's policy, so checking three pure rivals suffices
for this game. Pure Rock has exploitability 1 because Paper gives it payoff
-1. The uniform policy has expected payoff zero against every rival and hence
exploitability zero. It does not win every sampled hand.

A copied archive records the least-exploitable observed policy. Its history
cannot increase, but this archive does not supply parents, elites, or opponents.
It is a diagnostic archive, not a hall-of-fame training mechanism.

The difference matters: in a league containing pure Rock/Paper/Scissors and
one uniform policy, each pure policy scores 4 points (one win and one draw),
while the uniform policy scores 3 (three draws). Thus league-point selection
need not favor the least exploitable strategy. This example deliberately
exposes the consequences of its fitness definition.

## 9. Output, parameters, and return values

The console shows initial matches, early births, final standings, every knockout
round, both champions, and the diagnostic archive. For the checked seed-7 run:

- League champion `G19-N4`: counts `[5,4,3]`, 27 points, exploitability about 0.167.
- Knockout champion `G20-N7`: counts `[4,5,3]`, exploitability about 0.083.
- Least exploitable observation: `[4,4,4]`, already present in initialization.

That uniform policy's presence does not show that evolution learned it. These
are recorded outcomes, not guarantees for other seeds or budgets.

The result returns `population`, `standings`, `champion`, `initial_matches`,
`final_matches`, `births`, and `league_history`; `bracket_champion` and `bracket`
describe the knockout. `least_exploitable` and `archive_history` are diagnostics;
`league_matches` counts all-pairs matches across evaluated generations.

## 10. Applications and experiments

Competitive evaluation can train game strategies, simulated opponents, or
controllers whose success depends on another agent. Define the environment,
opponent schedule, scoring, reproduction, and independent progress checks.
This toy model has no sequential memory, movement, health, or physical combat.

Try ranking by raw expected payoff instead of match points, changing the bracket
seed while holding evolution fixed, or tracing an unchanged genome across
successive leagues. Record cycles and rival dependence rather than assuming
every generation improves an absolute score. Other environments need their
own progress diagnostics and may not permit this simple exploitability calculation.

The [Stanley and Miikkulainen study](https://nn.cs.utexas.edu/downloads/papers/stanley.jair04.pdf)
discusses direct competitive evaluation; [Rosin and Belew](https://pubmed.ncbi.nlm.nih.gov/10021751/)
study opponent-selection and historical-opponent mechanisms. This local
implementation uses its own token policies, analytical duels, league points,
reproduction operators, and bracket, rather than reproducing either full system.
