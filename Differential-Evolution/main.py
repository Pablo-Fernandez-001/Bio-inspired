import random
import matplotlib as plt
 
CR = 0.5 #crossover probability
F = 0.8 #diferention

'''

the vector's body
[chicken breast's percent, Sweet potato's percent, Brown rice's percent. Egg's percent, Beans' percent]


we must to find the best solution of each one, to have a good meal with the best percents, the problem wants:
    - 30% of protein
    - 15% of lipids
    - 55% of carbohydrates

'''


# combinations
def combination():
    items = []
    for i in range(5):
        quant = random.randint(0,199) + random.random()
        items.append(quant)
    return items


# combination() -> to show the vectors to work

#Population of vectors
def population(num):
    pop = []
    for i in range(num):
        pop.append(combination())
    return pop

pop = population(10) #to start with a number of population

# showing each one of vectors inside the popoulation
for i in pop:
    print(i)
    

#Making each dish with the percents than we want
def divergence (dish, show=True):
    carbs = dish[0]*0.05 + dish[1]*.24 + dish[2]*0.2 + dish[3]*0.015 +dish[4]*0.29
    prots = dish[0]*0.23 + dish[1]*.02 + dish[2]*0.026 + dish[3]*0.13 +dish[4]*0.095
    lips = dish[0]*0.05 + dish[1]*.0 + dish[2]*0.01 + dish[3]*0.089 +dish[4]*0.014
    
    
    total = carbs + lips + prots
    sum = sum(dish)
    
    porcCarb = (carbs/total)*100
    porcProt = (prots/total)*100
    porcLips = (lips/total)*100
    
    difCarb = abs(porcCarb-55)
    difProt = abs(porcProt-30)
    difLips = abs(porcLips-15)
    
    if show:
        print(f'Carbs: {porcCarb}')
        print(f'Lips: {porcLips}')
        print(f'Prots: {porcProt}')
        print(f'Total of grams: {sum}g')
    
    totalDif = difCarb + difLips + difProt
    return totalDif


x = combination()

# to show it
# print(x)
# print(divergence(x,show=True))


#Other three random vectors
def select3(parental, population):
    p2 = []
    three_vectors = []
    for v in population:
        if parental != v:
            p2.append(v)
    for j in range(3):
        rand = random.choices(p2)
        three_vectors.append(rand)
        p2.remove(rand)
    return three_vectors

pop= [[1,7,3],[4,4,4],[5,2,1],[0,0,0],[7,8,9]]
three = select3(pop[0],pop)

'''
print(pop)
print(pop[0])
print(three)
'''

#mutation function
def mutation(parentalVector,three):
  count = 0
  A = three[0]
  B = three[1]
  C = three[2]

  trial = []

  while count < len(parentalVector):
    R = random.random()
    if R < CR:
      X = A[count] + F*abs(B[count]-C[count])
      trial.append(X)
    else:
      trial.append(parentalVector[count])
    count += 1
  return trial

pop = [[1, 7, 3], [4, 4, 4], [5, 2, 1], [0, 0, 0], [7, 8, 9]]
parental = pop[0]
m = mutation(parental,select3(parental,pop))

'''
print(parental)
print(m)
print(pop)
'''


#choose the best vector in a population
def bestVector(pop):
  scores = []
  for i in pop:
    scores.append(divergence(i))
  indice = scores.index(min(scores))
  return pop[indice]

pop1 = population(10)
bestV = bestVector(pop1)

'''
print(pop1)
print(bestV)
print(divergence(bestV))
'''


# All functions
popul = population(5)
bests = []

for i in range(150):
  for j in popul:
    tri = select3(j,popul)
    trial = mutation(j,tri)
    if divergence(trial) < divergence(j):
      popul.remove(j)
      popul.append(trial)
  print(f'Best vector {bestVector(popul)}')
  print(f'Fitness value: {divergence(bestVector(popul))}')
  bests.append(divergence(bestVector(popul)))
  print()

plt.plot(bests)
plt.xlabel('Iterations')
plt.ylabel('Fitness value')
plt.title('Divergence values')
plt.show()
divergence([38.17914215025426, 19.177136865465904, 274.78521768501264, 257.12827590436353, 80.05218735225124],show=True)