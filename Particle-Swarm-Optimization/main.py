## PSO - Particle Swarm Optimization
import random
import numpy as np
import matplotlib.pyplot as plt

w = 0.8
c1 = 0.5
c2 = 0.5

def particle():
    while True:
        particle = []
        pos1 = []
        pos2 = []
        # we're using each day and each moment of the day, for that reason 6
        for i in range (6):
            rand = random.randint(0,3) + random.random()
            rand2 = random.randint(0,3) + random.random()
            pos1.append(rand)
            pos2.append(rand2)
        vel = [0,0,0,0,0,0]
        particle.append(pos1)
        particle.append(pos2)
        particle.append(vel)
        if sum(particle[0]) <= 13 and sum(particle[1]) <= 13:
            return particle
            break

part = particle()
print(part[0])
print(part[1])
print(part[2])


#population
def population(quant):
    particles = []
    for i in range(quant):
        particles.append(particle())
    return particles

pop = population(20)

print(pop[0])
print(pop[1])
print(len(pop))


#fitness function
def evaluate(particle, index):
    class1 = [3,2,1,2,4,2,5]
    class2 = [1,4,0,2,4,1.5]
    class3 = [1.5,2.5,1,2,3.5,1.5]
    classes = [class1, class2, class3]
    if sum(particle[index]) <=13:
        summ = 0
        for classs in classes:
            count = 0
            while count < len(particle[index]):
                double = [particle[index][count, classs[count]]]
                minimum = min(double)
                summ += minimum
                count += 1
        return summ / 39
    else:
        return 0.01

eval = evaluate()
print(f"Particle 0 {part[0]}")
print(evaluate(part,0))
print(f"Particle 1 {part[1]}")
print(evaluate(part,1))

#Personal Best Position - pbest
def pbest(particle):
    values = []
    count = 0
    while count < 2:
        if count == 0:
            best = particle[0]
        elif count == 1:
            if evaluate(particle, count) > evaluate(particle, 0):
                best = particle [1]
        count += 1
        return best
    
print(part[0])
print(part[1])
print(pbest(part))
print(evaluate(part,0))
print(evaluate(part,1))


#global best position - gbest
def simple_evaluate(particle):
    class1 = [3,2,1,2,4,2,5]
    class2 = [1,4,0,2,4,1.5]
    class3 = [1.5,2.5,1,2,3.5,1.5]
    classes = [class1, class2, class3]
    if sum(particle) <=13:
        summ = 0
        for classs in classes:
            count = 0
            while count < len(particle):
                double = [particle[count, classs[count]]]
                minimum = min(double)
                summ += minimum
                count += 1
        return summ / 39
    else:
        return 0.01
    
    
def gbest(generated_population):
    pbest = []
    for i in generated_population:
        pbest.append(list(pbest(i)))
        
    for index in pbest:
        if pbest.index(index) == 0:
            gbest = pbest[0]
        else:
            if simple_evaluate(index) > simple_evaluate(gbest):
                gbest = index
    return gbest


best = gbest(pop)
print(best)
print(simple_evaluate(best))

#update of particle velocity
def new_velocity(particle, population):
    r1 = random.random()
    r2 = random.random()
    vel = part[2]
    new_v = w*np.array(vel) + c1*r1*(np.array(pbest(particle))-np.array(particle[1])) + c2*r2*(np.array(gbest(population))-np.array(particle[1]))
    return new_v

p = pop[0]
vel = p[2]
new_vel = new_velocity(p, pop)
print(p)
print(vel)
print(new_vel)

#New Particle Position and New Particle
def new_position(particle, population):
    nvel = new_velocity(particle, population)
    new = p[1] + nvel
    return new

def new_particle(particle, population):
    new_p = [np.array(p[0]), new_position(particle,population), new_velocity(particle, population)]
    return new_p

pop1 = population(20)
p1 = pop1[0]
new_particle_ = new_particle(p1, pop1)

print(p1)
print()
print(new_particle_)

#Running the algorithm
# making all again
population1 = population(20)
graph = []

for i in range(100):
    best = gbest(population1)
    newPop = []
    for j in population1:
        new_particle_ = new_particle(j, population1)
        newPop.append(new_particle_)
    population1 = newPop
    graph.append(evaluate(simple_evaluate(best)))
    print(f'Best solution of the population: {best}')
    print(f'Fitness value of the solution: {simple_evaluate(best)}')
    print(sum(best))
    
#Ploting the solution
plt.plot(graph)
plt.title('Course use')
plt.show()