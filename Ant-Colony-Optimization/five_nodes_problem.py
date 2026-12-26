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
# The code below is copied from the five-node notebook without corrections.


# SOURCE: Bioinspired_Artificial_intelligence_algorithms_ACO_5_nodes.ipynb
# Code cells are kept in their original order, including demonstration calls.

# %% Notebook code cell 2
import random

ab = ['AB',['BD','BE','BC'],5,1]
bc = ['BC',['CD','CE'],11,1]
ac = ['AC',['CB','CD','CE'],6,1]
cb = ['CB',['BD','BE'],11,1]
ae = ['AE',[],30,1]
cd = ['CD',['DE'],17,1]
bd = ['BD',['DC','DE'],6,1]
ce = ['CE',[],10,1]
be = ['BE',[],16,1]
de = ['DE',[],4,1]
dc = ['DC',['CE'],17,1]

edges = [ab,bc,ac,cb,ae,cd,bd,ce,be,de,dc]

# %% Notebook code cell 3
bd[2]

# %% Notebook code cell 7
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


# %% Notebook code cell 8
probabs(['AB','AC','AD'])

# %% Notebook code cell 10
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


# %% Notebook code cell 11
probabs(['AB','AC','AD'])


# %% Notebook code cell 12
chooseEdges(['AB','AC','AD'])



# %% Notebook code cell 14
def ant():
  starters = [ab,ac,ae]
  path = []

  starter = chooseEdges(['AB','AC','AE'])
  path.append(starter)

  if 'E' in path[-1]:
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


# %% Notebook code cell 15
ant()






# %% Notebook code cell 17
def length(ant):
  summ = 0
  for i in ant:
    for j in edges:
      if i == j[0]:
        summ += j[2]
  return summ


# %% Notebook code cell 18
length(['AD'])


# %% Notebook code cell 22
#Pheromone evaporation

def evaporation(evap):
  for i in edges:
    i[3] = i[3]*(1-evap)

#Pheromone Update

def update_pherom(ants):
  for i in ants:
    pherom = 1/(length(i))
    for j in i:
      for k in edges:
        if k[0] == j:
          k[3] = k[3] + pherom


# %% Notebook code cell 23
for i in edges:
  print(i)


# %% Notebook code cell 24
evaporation(0.3)

for i in edges:
  print(i)



# %% Notebook code cell 25
ants = [['AB','BD'],['AD']]
update_pherom(ants)

for i in edges:
  print(i)




# %% Notebook code cell 27
#Running the algorithm

for i in range(10):
  evaporation(0.3)
  ants = []
  for j in range(5):
    ants.append(ant())
  update_pherom(ants)


for i in edges:
  print(i[0],i[3])

for k in ants:
  print(k)

