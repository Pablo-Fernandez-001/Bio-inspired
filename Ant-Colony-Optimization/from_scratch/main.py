# Independent teaching version; standard library only. See README.md.
# Ant Colony Optimization - problem statement from the supplied diagrams
#
# IMAGE 1: GRAPH AND PROBLEM PARAMETERS
# Find a route from A (start) to D (destination) with the lowest total distance.
# B and C are intermediate nodes. Ants explore alternatives and leave pheromone
# on the edges they use so later ants can use that information when choosing.
#
#                         B
#                    8  / | \  8
#                      /  |  \
#                     A---+---D       A-D distance: 22
#                      \  |  /
#                   14  \ | /  10
#                         C
#                     B-C distance: 9
#
# The crossing in the drawing is not an additional node.
# Edge identifiers describe travel direction: AB means A -> B.
# BC and CB represent opposite directions along the same drawn connection.
#
#     Edge    From    To    Distance
#     AB      A       B         8
#     BD      B       D         8
#     AC      A       C        14
#     CD      C       D        10
#     AD      A       D        22
#     BC      B       C         9
#     CB      C       B         9
#
# These distances follow the supplied images. In particular, BC and CB both
# have distance 9; they should not silently receive different distances.
#
# IMAGE 2: HOW TO REPRESENT AN EDGE AND ITS POSSIBLE CONTINUATIONS
# Store one edge as a four-element list:
#
#     [edge_name, next_edge_names, distance, pheromone]
#
# The example shown in the image is:
#
#     ac = ['AC', ['CB', 'CD'], 14, 1]
#
#     ac[0] -> 'AC': move from A to C.
#     ac[1] -> ['CB', 'CD']: after arriving at C, choose C -> B or C -> D.
#     ac[2] -> 14: distance of AC alone, not the length of a complete route.
#     ac[3] -> 1: initial pheromone level on AC; it changes during the search.
#
# Only edges leaving the current arrival node can be valid continuations.
# For this small example, the continuation lists avoid immediate backtracking:
#
#     ab = ['AB', ['BC', 'BD'],  8, 1]
#     ac = ['AC', ['CB', 'CD'], 14, 1]
#     ad = ['AD', [],           22, 1]
#     bc = ['BC', ['CD'],        9, 1]
#     cb = ['CB', ['BD'],        9, 1]
#     bd = ['BD', [],            8, 1]
#     cd = ['CD', [],           10, 1]
#
# An empty continuation list means the ant has reached D and stops.
# At A, the initial choices are ['AB', 'AC', 'AD'].
#
# A COMPLETE ROUTE is a sequence of connected edge identifiers, for example:
#
#     ['AB', 'BD']       -> A -> B -> D; distance = 8 + 8 = 16.
#     ['AC', 'CD']       -> A -> C -> D; distance = 14 + 10 = 24.
#     ['AC', 'CB', 'BD'] -> A -> C -> B -> D; distance = 14 + 9 + 8 = 31.
#     ['AD']             -> A -> D; distance = 22.
#
# The graph, edge records, and complete routes are different objects: one edge
# record describes a possible step, while a route describes an ant's whole trip.

"""Reviewed four-node course graph; shared ACO logic lives in aco.py."""

from aco import print_results, run as optimize


DESTINATION = "D"
EDGE_DATA = (
    ("AB", ("BC", "BD"), 8, 1),
    ("AC", ("CB", "CD"), 14, 1),
    ("AD", (), 22, 1),
    ("BC", ("CD",), 9, 1),
    ("CB", ("BD",), 9, 1),
    ("BD", (), 8, 1),
    ("CD", (), 10, 1),
)


def run(ants=5, iterations=10, evaporation=0.3, seed=7):
    return optimize(EDGE_DATA, destination=DESTINATION, ants=ants,
                    iterations=iterations, evaporation=evaporation, seed=seed)


def main():
    print_results(run(), start="A")


if __name__ == "__main__":
    main()
