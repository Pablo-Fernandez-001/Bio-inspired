# imports
import time
import random
import math
import sys


#vars
people = [('Lisbon','LIS'),
          ('Madrid','MAD'),
          ('Paris','CDG'),
          ('Dublin','DUB'),
          ('Brussels','BRI'),
          ('London','LHR')] # it's a cities list

destiny = 'FCO' # Rome airport it's the destiny, all of them want to go to Rome

#example
flights = {('BRU', 'FCO'): ['15:44', '18:55', 382]} # dictionary

print(f"Fligths hour and gate: { flights[('BRU', 'FCO')] }") # just to show it


flights = {}
for row in open ('./flights.txt'):
    print(row.split(','))
    origin, destiny, departure, arrival, price = row.split(',')
    print(f"origin: {origin}, destiny: {destiny}, departure: {departure}, arrival: {arrival}, price: {price}")
    flights.setdefault((origin, destiny), []) #creating keys according the variables origin and destiny
    flights[(origin, destiny)].append((departure,arrival,int(price)))
    
print(f"Arrival: \n{flights}")
print(f"Arrival2: \n{flights[('LIS','FCO')]}")
print(f"Arrival3: \n{flights[('FCO','LIS')]}")

#we're going to select the best flights into our genetic-algorithm
def print_schedule(schedule):
    flight_id = -1
    total_price = 0
    for i in range(len(schedule) // 2):
        name = people[i][0]
        #print(name)
        origin = people[i][1]
        #print(origin)
        flight_id += 1
        going = flights[(origin, destiny)][schedule[flight_id]]
        print(f'Origin Flight: {str(going)}')
        total_price += going[2]
        returning = flights[(destiny, origin)][schedule[flight_id]]
        print(f'Returning Flight: {str(returning)}')
        total_price += returning[2]
        print('%10s%10s %5s-%5s U$%3s %5s-%5s U$%3s' %(name, origin, going[0], going[1], going[2],
                                                        returning[0], returning[1], returning[2]))
        
    print("Total price: ", total_price)
    
# Hours to minutes
def get_minutes(hour):
    t = time.strptime(hour, '%H:%M')
    minutes = t[3] * 60 + t[4]
    return minutes

# Fitness Function
def fitness_function(schedule):
    # initialize with the worst posible values
    total_price = 0
    last_arrival = 0 # earliest posible time into the day
    first_departure =  1439 # 23:59 hour converted on minutes
    
    flight_id = -1
    for i in range(len(schedule) // 2):
        origin = people[i][1]
        flight_id += 1
        going = flights[(origin, destiny)][schedule[flight_id]]
        flight_id += 1
        returning = flights[((destiny, origin))][schedule[flight_id]]
        
        total_price += going[2]
        total_price += returning[2]
        
        
        if last_arrival < get_minutes(going[1]):
            last_arrival = get_minutes(going[1])
        
        if first_departure > get_minutes(returning[0]):
            first_departure = get_minutes(returning[0])
            
    
    print(f"Total Price: {total_price}, Last arrival: {last_arrival}, First departure: {first_departure}")



    total_wait = 0
    flight_id = 1
    for i in range(len(schedule)//2):
        origin = people[i][1]
        flight_id += 1
        going = flights[(origin, destiny)][schedule[flight_id]]
        flight_id += 1
        returning = flights[(destiny, origin)][schedule[flight_id]]
        
        # the last arrival its 1295 and we get the flight minutes on air to get the wait of this one
        total_wait += last_arrival - get_minutes(going[1])
        # adding the returning to  know the wait time
        total_wait += get_minutes(returning[0]) - first_departure
    
    # two variables of returning
    return total_wait + total_price



# Examples
# fitness_function([1,4, 3,1, 8,3, 6,3, 2,4, 5,3])
# print_schedule([1,4, 3,1, 8,3, 6,3, 2,4, 5,3])

domain = [(0,9)] * (len(people) * 2)

# Mutation
def mutation(domain, schedule, probability):
    #random gene
    gene = random.randint(0, len(domain) - 1)
    #mutant
    mutant = schedule
    if random.random() < probability:
        if schedule[gene] != domain[gene][0]:
            mutant = schedule[0:gene]+ [schedule[gene]+1] + schedule[gene + 1 :]
        else:
            if schedule[gene] != domain[gene][1]:
                mutant = schedule[0:gene] + [schedule[gene] +1] + schedule[gene+1:]
        return mutant
    
# test using
mutation (domain, [6, 7, 6, 7, 3, 9, 7, 7, 0, 7, 6, 7], 0.9)

#crossover between two individuals
def crossover(domain, individual1, individual2):
    gene = random.randint(1, len(domain) - 2)
    #combination
    return individual1[0:gene] + individual2[gene:]

#genetic algorithm
poputlation_out = 100
elitism_out = 0.2
generations = 500
mutation_prob = 0.05


def genetic_algorithm(domain, fitness_function, population_size=poputlation_out,elitism = elitism_out, number_of_generations=generations, mutation_probability = mutation_prob):
    population = []
    for i in range(population_size):
        individual = [random.randint(domain[i][0], domain[i][1]) for i in range(len(domain))]
        population.append(individual)
    
    #print(population)
    #print(len(population))
    number_elitism = int(elitism * population_size)
    #print(number_elitism)
    
    for i in range(number_of_generations):
        costs = [(fitness_function(individual), individual) for individual in population]
        #print(costs)
        costs.sort()
        #print(costs)
        ordered_individuals = [individual for (cost, individual) in costs]
        #print(ordered_individuals)
        population = ordered_individuals[0:number_elitism]
        while len(population) < population_size:
            i1 = random.randint(0, number_elitism)
            i2 = random.randint(0, number_elitism)
            # print(i1, i2, ordered_individuals[i1], ordered_individuals[i2])
            new_individual = crossover(domain, ordered_individuals[i1], ordered_individuals[i2])
            # print(new_individual)
            new_individual_mutation = mutation(domain, new_individual, mutation_probability)
            # print(new_individual_mutation)
            population.append(new_individual_mutation)
    
    #print(f'Population size: {len(population)}')
    #print(costs)
    return costs[0][1]

solution = genetic_algorithm(domain, fitness_function, 100, 0.2, 100, 0.05)
fitness_function(solution)
print_schedule(solution)
