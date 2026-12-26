# Clonal Selection and Three Immune Extras: From Scratch

Course section 5 for `main.py`; the three `[Extra]` files were added outside the course.

[Current project guide](../README.md) | [Full mathematical development](../MATHEMATICS.md) | [Repository guide](../../README.md)

## What this version is

This subfolder contains executable algorithm code using **only Python's standard
library**. It does not import the parent's implementation. Standard modules such
as `random` and `math` provide random draws and elementary functions; selection,
updates, scoring, and bookkeeping remain visible in the source. The current
parent version is preserved so the two can be compared.

Reconstruct the supplied 11 by 11 binary digit 8. A candidate is a list of 121 bits, and affinity counts matching pixels. The extra files separately demonstrate negative selection, immune networks, and dendritic cells.

## Follow the implementation

1. `antibody()` and `population()` create random bit patterns.
2. `affinity()` scores matches; `selected()` retains high-affinity parents.
3. `cloning()` distributes an exact integer clone budget proportionally, using largest remainders and independent pixel copies.
4. `hypermutation()` flips bits with lower probability for better matches; add random newcomers to restore population size.
5. `run_algorithm()` tracks the best observed image separately from replacement. `antibody_image()` builds eleven ordinary list rows for terminal display.

## Equations and why the operations exist

```text
affinity(a, target) = sum_j I(a_j == target_j)
mutation_probability(a) = (1 - affinity(a,target)/121) * factor
ideal_clones_i = clone_budget * affinity_i / sum_parent affinity
```

Clone allocation needs integer rounding that preserves the total budget; independent round() calls need not do so. Copies must not share pixel lists. The archive records the best seen pattern but is not inserted as a new elite into the course replacement cycle.

The linked mathematical guide defines the symbols, derives the course or
supplement model, and discusses applications. This folder's differences below
take precedence when the parent guide describes external-library output.

## Relation to the original

Search operators retain the reviewed notebook model and its correctness fixes. NumPy reshaping becomes explicit list slicing, and Matplotlib becomes an ASCII image. The seed-7 search result matches the reviewed parent. All three standard-library extras are copied into this subfolder, without parent imports.

## Run and verify

From the repository root:

```powershell
python -S -B Clonal-Selection-Algorithm/from_scratch/main.py
python -B -m unittest discover -s tests -p test_from_scratch.py -v
```

`-S` disables loading site-packages; these scripts need no pip installation.
The demonstration prints its result and does not download data or open plots.
All code and comments are in English.

## Interpretation and limits

This reconstructs a known target, rather than learning digit classes. The three extras use distinct objectives and should not be interpreted as alternative implementations of clonal selection.

| Extra file | What is implemented explicitly | Main equation |
| --- | --- | --- |
| `[Extra]_negative_selection_main.py` | Generate detectors that do not match normal bit patterns; test new samples | Hamming(a,b) = sum_j I(a_j != b_j) |
| `[Extra]_immune_network_main.py` | Mutate candidate images and suppress near duplicates | Keep candidates whose distance from retained prototypes exceeds the suppression radius |
| `[Extra]_dendritic_cells_main.py` | Accumulate danger/safety evidence per antigen and aggregate mature contexts | MCAV(id) = mature presentations / all presentations |

Use quoted filenames to run the extras. The parent mathematical guide derives their exact signal formulas, detector radius rules, and interpretation limits.
