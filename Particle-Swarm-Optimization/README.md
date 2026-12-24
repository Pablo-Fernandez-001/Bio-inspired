# Particle Swarm Optimization — course section 6

This folder belongs to the learner's course transcription. At this documentation
update, `main.py` is empty. The course notebook
[`[ENG]_PSO_time_allocation_problem.ipynb`](%5BENG%5D_PSO_time_allocation_problem.ipynb)
is present and has been read for the mathematical explanation. No optimizer has
been added or substituted for the learner's transcription.

Start with [the complete derivation notes](MATHEMATICS.md): particle states,
personal/social memory, velocity and position updates, an explicit numerical
iteration, a limited stability analysis, and the notebook's actual six-variable
time-allocation objective. The guide derives its attainable optimum and explains
the notebook's memory, velocity, and constraint-handling limitations. It also
distinguishes the original PSO concept from the later inertia-weight form.

The notebook uses 20 particles, 100 iterations, inertia `w=0.8`, and attraction
coefficients `c1=c2=0.5`. Its state stores an initial position, a current position,
and velocity. See the mathematical guide before assuming that its `pbest()` is
a complete best-so-far memory or that its stored velocity equals the displacement
used to create its new position. These details matter during transcription.

See [shared mathematical foundations](../docs/MATHEMATICAL-FOUNDATIONS.md) for
random-variable notation, feasible domains, archives, and the distinction between
observed convergence and a proof. PSO and Ant Colony Optimization are course
material; the supplemental folders are identified in the [main index](../README.md).
