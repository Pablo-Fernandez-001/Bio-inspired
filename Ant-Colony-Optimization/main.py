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

#imports
import random

#creating edges
ab = ['AB',['BC','BD'],8,1]
ac = ['AC',['BC','BD'],14,1]
ad = ['AD',[],22,1]
bc = ['BC',['CD'],7,1]
cb = ['CB',['BD'],9,1]
bd = ['BD',[],8,1]
cd = ['CD',[],10,1]

edges = [ab,ac,ad,bc,cb,bd,cd]

#probability of edge selection
def probabs(adja):
    dists = []
    fer = []
    for i in adja:
        for j in edges:
            if j[0] == i:
                dists.append(j[2])
                fer.append(j[3])
    
    attractivities = []
    count = 0
    while count < len(adja):
        atract = fer[count]*(1/(dists[count]))
        attractivities.append(atract)
        count += 1
    
    summ = sum(attractivities)
    probs = []
    for i in attractivities:
        prob = (i/summ)
        probs.append(prob)
    
    return probs

probabs(['BC', 'BD'])

#choosing adjacent edges - roullete wheel technique
def chooseEdges(adjs):
    probab = probabs(adjs)
    thresholds = []
    summ = 0
    for i in probab:
        summ += i
        thresholds.append(summ)
    r = random.random()
    count = 0
    for i in thresholds:
        if r > i:
            count += 1
    return adjs[count]

probabs(['AB','AC','AD'])

chooseEdges(['AB','AC','AD'])

#Generating paths and ants

def ant():
  starters = [ab,ac,ad]
  path = []

  starter = chooseEdges(['AB','AC','AD'])
  path.append(starter)

  if 'D' in path[-1]:
    return path
  else:
    while True:
      for i in edges:
        if path[-1] == i[0]:
          adj = i[1]
          if len(adj)==0:
            break
          else:
            adj_random = chooseEdges(adj)
            path.append(adj_random)
      return path
      break

ant()


#path length function
def length(ant):
    summ = 0
    for i in ant:
        for j in edges:
            if i == j[0]:
                summ += j[2]
    return summ

length(['AD'])

#pheromoe evaporation
def evaporation(evap):
    for i in edges:
        i[3] = i[3]*(1-evap)

#pheromone update
def update_pheromone(ants):
    for i in ants:
        pheromone = 1/(length(i))
        for j in i:
            for k in edges:
                if k[0]==j:
                    k[3] = k[3] + pheromone

evaporation(0.3)

for i in edges:
    print(i)
    
ants = [['AB','BD'],['AD']]
update_pheromone(ants)

for i in edges:
    print(i)
    
    
#Running the algorithm
for i in range(10):
    evaporation(0.3)
    ants=[]
    for j in range(5):
        ants.append(ant())
    update_pheromone(ants)
    

for i in edges:
    print(i[0],i[3])
    

for k in ants:
    print(k)
    
