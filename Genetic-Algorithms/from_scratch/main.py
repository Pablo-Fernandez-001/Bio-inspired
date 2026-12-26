# Independent teaching version; standard library only. See README.md.
"""Genetic search for group flights using the course's cost and waiting model."""

# CASE STUDY: CHOOSE FLIGHTS FOR A GROUP MEETING IN ROME
#
# PROBLEM AND INPUTS
# Six travelers must fly to FCO (Rome) and return to their original cities:
#     Lisbon/LIS, Madrid/MAD, Paris/CDG, Dublin/DUB, Brussels/BRU, London/LHR.
# flights.txt supplies origin, destination, departure, arrival, and ticket price.
# One route option is represented as (departure_time, arrival_time, price).
# Example format only: ("08:00", "10:00", 150).
#
# DEFAULT SEARCH PARAMETERS
# Population: 100 schedules; elite fraction: 0.2; generations: 100.
# Mutation probability per child: 0.05; random seed: 7.
# Each gene's valid indices come from the number of options on its route.
#
# CANDIDATE FORMAT
# A schedule has 12 integer genes, in the traveler order listed above:
#     [outbound_0, return_0, outbound_1, return_1, ..., outbound_5, return_5]
# Example: [1, 4, 3, 1, 8, 3, 6, 3, 2, 4, 5, 3].
# The first pair selects Lisbon's second outward and fifth return option.
#
# OBJECTIVE AND EXPECTED RESULT
# Minimize total ticket prices + total person-minutes waiting.
# Outward waiting: latest group arrival minus each person's arrival time.
# Return waiting: each person's departure minus the earliest group departure.
# The implicit exchange rate is one currency unit per person-minute.
# Output is a valid schedule, its decoded flights, ticket total, and objective.
# Clock times are same-day values; the model does not enforce a visit duration.

import csv
from functools import cache
import math
from pathlib import Path
import random


PEOPLE = (
    ("Lisbon", "LIS"), ("Madrid", "MAD"), ("Paris", "CDG"),
    ("Dublin", "DUB"), ("Brussels", "BRU"), ("London", "LHR"),
)
DESTINATION = "FCO"
FLIGHTS_PATH = Path(__file__).resolve().parents[1] / "flights.txt"


@cache
def get_minutes(hour):
    """Cache time conversions reused by thousands of fitness evaluations."""
    hours, minutes = map(int, hour.split(":"))
    if not 0 <= hours < 24 or not 0 <= minutes < 60:
        raise ValueError(f"Invalid departure/arrival time: {hour!r}")
    return 60 * hours + minutes


def load_flights(path=FLIGHTS_PATH):
    """Load route options independently of the shell's working directory."""
    flights = {}
    with Path(path).open(encoding="utf-8", newline="") as source:
        for line_number, row in enumerate(csv.reader(source), start=1):
            if not row:
                continue
            if len(row) != 5:
                raise ValueError(f"Flight row {line_number} must contain five fields.")
            origin, destination, departure, arrival, price = (field.strip() for field in row)
            get_minutes(departure)
            get_minutes(arrival)
            price = int(price)
            if not origin or not destination or price < 0:
                raise ValueError(f"Invalid route or price on flight row {line_number}.")
            flights.setdefault((origin, destination), []).append((departure, arrival, price))
    return flights


def flight_domain(flights):
    """Use actual route lengths instead of assuming ten options everywhere."""
    domain = []
    for _, origin in PEOPLE:
        for route in ((origin, DESTINATION), (DESTINATION, origin)):
            if not flights.get(route):
                raise ValueError(f"No flights available for {route}.")
            domain.append((0, len(flights[route]) - 1))
    return domain


def selected_flights(schedule, flights):
    """Decode adjacent genes as separate outbound and return flight indices."""
    if len(schedule) != 2 * len(PEOPLE):
        raise ValueError("A schedule needs two flight indices per traveler.")
    selected = []
    for index, (_, origin) in enumerate(PEOPLE):
        outbound_options = flights[(origin, DESTINATION)]
        return_options = flights[(DESTINATION, origin)]
        outbound_index, return_index = schedule[2 * index:2 * index + 2]
        if (not isinstance(outbound_index, int) or not isinstance(return_index, int)
                or not 0 <= outbound_index < len(outbound_options)
                or not 0 <= return_index < len(return_options)):
            raise ValueError("Flight indices must belong to their route's domain.")
        selected.append((outbound_options[outbound_index], return_options[return_index]))
    return selected


def fitness_function(schedule, flights):
    """Minimize ticket cost plus person-minutes waiting, without debug output."""
    selected = selected_flights(schedule, flights)
    arrivals = [get_minutes(outbound[1]) for outbound, _ in selected]
    departures = [get_minutes(returning[0]) for _, returning in selected]
    ticket_cost = sum(outbound[2] + returning[2] for outbound, returning in selected)
    latest_arrival, earliest_departure = max(arrivals), min(departures)
    waiting = sum(latest_arrival - arrival for arrival in arrivals)
    waiting += sum(departure - earliest_departure for departure in departures)
    return ticket_cost + waiting


def print_schedule(schedule, flights):
    total_price = 0
    print("City        Origin  Outbound      Price       Return        Price")
    for (city, origin), (outbound, returning) in zip(PEOPLE, selected_flights(schedule, flights)):
        print(f"{city:11} {origin:6}  {outbound[0]}-{outbound[1]}  USD {outbound[2]:4}  "
              f"{returning[0]}-{returning[1]}  USD {returning[2]:4}")
        total_price += outbound[2] + returning[2]
    print(f"Total ticket price: USD {total_price}")


def mutation(domain, schedule, probability, rng=random):
    if len(schedule) != len(domain) or not domain or not 0 <= probability <= 1:
        raise ValueError("Use matching nonempty genes/domains and a probability in [0, 1].")
    child = schedule[:]
    if rng.random() < probability:
        gene = rng.randrange(len(domain))
        lower, upper = domain[gene]
        # Preserve the notebook's downward step, or upward step at the lower bound.
        if child[gene] > lower:
            child[gene] -= 1
        elif child[gene] < upper:
            child[gene] += 1
    return child


def crossover(domain, individual1, individual2, rng=random):
    if len(domain) < 2 or len(individual1) != len(domain) or len(individual2) != len(domain):
        raise ValueError("Crossover needs matching chromosomes with at least two genes.")
    cut = rng.randrange(1, len(domain))
    return individual1[:cut] + individual2[cut:]


def genetic_algorithm(domain, objective, population_size=100, elitism=0.2,
                      number_of_generations=100, mutation_probability=0.05, seed=7):
    """Return the best evaluated chromosome; unchanged elites reuse their scores."""
    if (not isinstance(population_size, int) or population_size < 2
            or not isinstance(number_of_generations, int) or number_of_generations < 1
            or not 0 < elitism < 1 or not 0 <= mutation_probability <= 1
            or len(domain) < 2
            or any(not isinstance(lo, int) or not isinstance(hi, int) or lo > hi
                   for lo, hi in domain)):
        raise ValueError("Use ordered integer domains, valid probabilities, and positive run counts.")
    elite_count = int(elitism * population_size)
    if not 1 <= elite_count < population_size:
        raise ValueError("Retain at least one elite and leave room for children.")

    def evaluate(candidate):
        value = float(objective(candidate))
        if not math.isfinite(value):
            raise ValueError("The objective must return a finite cost.")
        return value, candidate

    rng = random.Random(seed)
    scored = [evaluate([rng.randint(lo, hi) for lo, hi in domain])
              for _ in range(population_size)]
    for _ in range(number_of_generations):
        scored.sort(key=lambda item: item[0])
        elites = scored[:elite_count]
        following = elites[:]
        while len(following) < population_size:
            first, second = rng.choice(elites)[1], rng.choice(elites)[1]
            child = crossover(domain, first, second, rng)
            following.append(evaluate(mutation(domain, child, mutation_probability, rng)))
        scored = following
    return min(scored, key=lambda item: item[0])[1][:]


def main():
    flights = load_flights()
    solution = genetic_algorithm(flight_domain(flights),
                                 lambda schedule: fitness_function(schedule, flights))
    print_schedule(solution, flights)
    print(f"Objective (ticket cost + person-minutes waiting): {fitness_function(solution, flights)}")


if __name__ == "__main__":
    main()
