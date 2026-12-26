# Colosseum: Competitive Evolution: From Scratch

Supplement created for this repository; no course notebook exists for this project.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Evolve rock-paper-scissors mixed strategies represented by integer action tokens. Competitors earn scores against their current opponents; this differs from a fixed objective independent of the population.

## Follow the implementation

1. `policy()` normalizes action counts into probabilities.
2. `duel()` computes the expected payoff of two mixed strategies.
3. `league()` evaluates all pairs; `breed()` selects parents, combines tokens, and mutates while recording ancestry.
4. `run()` repeats leagues and reproduction, tracking exploitability separately.
5. `knockout()` runs a final bracket, explicitly handling byes and tied encounters.

## Equations and why the operations exist

```text
p_action = action_tokens / total_tokens
expected_payoff(p,q) = sum_i sum_j p_i * payoff_ij * q_j
exploitability(p) = max_pure_opponent expected_payoff(opponent,p)
```

League fitness depends on who else is present, so a league winner can still be vulnerable to an absent opponent. Exploitability is an independent robustness diagnostic. A knockout winner also depends on bracket pairings and tie lotteries.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

This independent copy retains all explicit probability, league, reproduction, and tournament operations. No game engine or evolutionary optimization library performs the algorithm.

## Run and verify

From the repository root:

```powershell
python -S -B Colosseum-Model/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

Colosseum is this repository's teaching name, not a separate standardized optimizer. The archive is diagnostic, not an injected elite, and favorable matches do not imply universal strength.
