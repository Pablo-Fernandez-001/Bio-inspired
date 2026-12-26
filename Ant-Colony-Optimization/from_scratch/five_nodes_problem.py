# Independent teaching version; standard library only. See README.md.
# Ant Colony Optimization - five-node problem from the supplied image
#
# PROBLEM AND INPUTS
# Find a route from A (start) to E (destination) with the lowest total distance.
# B, C, and D are intermediate nodes. A route may reach E without visiting all
# of them. The graph contains five nodes, not an extra node at each crossing.
#
# The connections can be read as these paths and additional links:
#
#     A --5--> B --6--> D --4--> E
#     A --6--> C ------10------> E
#     A --------------30-------> E
#
#     Additional links: B -> E = 16
#                       B -> C = 11; C -> B = 11
#                       C -> D = 17; D -> C = 17
#
# Repeated letters in this text diagram refer to the same node.
# Edge names specify direction: AB means A -> B; DC means D -> C.
# Opposite directions have separate records, even when their distances match.
#
# GRAPH PARAMETERS
#     Edge    From    To    Distance    Initial pheromone
#     AB      A       B         5              1
#     AC      A       C         6              1
#     AE      A       E        30              1
#     BD      B       D         6              1
#     BE      B       E        16              1
#     BC      B       C        11              1
#     CB      C       B        11              1
#     CD      C       D        17              1
#     CE      C       E        10              1
#     DE      D       E         4              1
#     DC      D       C        17              1
#
# EDGE FORMAT
#     [edge_name, next_edge_names, distance, pheromone]
#
# The image defines these eleven records and permitted continuations:
#
#     ab = ['AB', ['BD', 'BE', 'BC'],  5, 1]
#     ac = ['AC', ['CB', 'CD', 'CE'],  6, 1]
#     ae = ['AE', [],                30, 1]
#     bd = ['BD', ['DE', 'DC'],       6, 1]
#     be = ['BE', [],                16, 1]
#     bc = ['BC', ['CD', 'CE'],      11, 1]
#     cb = ['CB', ['BD', 'BE'],      11, 1]
#     cd = ['CD', ['DE'],            17, 1]
#     ce = ['CE', [],                10, 1]
#     de = ['DE', [],                 4, 1]
#     dc = ['DC', ['CE'],            17, 1]
#
# For example, bd = ['BD', ['DE', 'DC'], 6, 1] means:
#     bd[0]: travel from B to D.
#     bd[1]: after BD, choose D -> E or D -> C.
#     bd[2]: traveling along BD costs 6 distance units.
#     bd[3]: BD starts with pheromone 1; this value may change during search.
#
# An empty next-edge list marks arrival at E. At A, initial choices are
# ['AB', 'AC', 'AE']. Every continuation must start at the previous edge's end.
# Follow the listed continuations: they encode more than the arrival node alone.
# For example, CD permits only DE, whereas BD permits DE or DC after reaching D.
#
# COMPLETE ROUTE FORMAT
# A route is a list of connected edge identifiers, rather than one edge record:
#
#     ['AB', 'BD', 'DE']       -> A -> B -> D -> E
#                                distance = 5 + 6 + 4 = 15
#     ['AC', 'CE']             -> A -> C -> E
#                                distance = 6 + 10 = 16
#     ['AB', 'BE']             -> A -> B -> E
#                                distance = 5 + 16 = 21
#     ['AE']                   -> A -> E
#                                distance = 30
#     ['AB', 'BD', 'DC', 'CE'] -> A -> B -> D -> C -> E
#                                distance = 5 + 6 + 17 + 10 = 38
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize the sum of distances of the route's edges while ending at E.
# A -> B -> D -> E, with distance 15, is the shortest permitted route here.
# The expected result is a complete route and its total distance; pheromone
# levels describe learned edge preference, not the distance of the whole route.
# The reviewed code below preserves this graph and uses shared ACO logic.

"""Reviewed five-node course graph; shared ACO logic lives in aco.py."""

from aco import print_results, run as optimize


DESTINATION = "E"
EDGE_DATA = (
    ("AB", ("BD", "BE", "BC"), 5, 1),
    ("AC", ("CB", "CD", "CE"), 6, 1),
    ("AE", (), 30, 1),
    ("BD", ("DE", "DC"), 6, 1),
    ("BE", (), 16, 1),
    ("BC", ("CD", "CE"), 11, 1),
    ("CB", ("BD", "BE"), 11, 1),
    ("CD", ("DE",), 17, 1),
    ("CE", (), 10, 1),
    ("DE", (), 4, 1),
    ("DC", ("CE",), 17, 1),
)


def run(ants=5, iterations=10, evaporation=0.3, seed=7):
    return optimize(EDGE_DATA, destination=DESTINATION, ants=ants,
                    iterations=iterations, evaporation=evaporation, seed=seed)


def main():
    print_results(run(), start="A")


if __name__ == "__main__":
    main()
