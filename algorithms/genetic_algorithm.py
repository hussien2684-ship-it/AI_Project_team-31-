
import random
import time
from typing import List, Tuple
import matplotlib.pyplot as plt


def genetic_algorithm(
    items: List[int],
    bin_capacity: int,
    max_bins: int,
    population_size: int,
    generations: int,
    mutation_rate: float = 0.05
):

    validate_inputs(
        items, bin_capacity, max_bins,
        population_size, generations, mutation_rate
    )

    start_time = time.perf_counter()

    population = create_population(items, population_size)

    best_fitness_history = []
    best_individual = None
    best_fitness = 0

    for generation in range(generations):

        fitness_scores = evaluate_population(
            population, items, bin_capacity, max_bins
        )

        # Keep the best solution found so far.
        current_best_index = fitness_scores.index(max(fitness_scores))
        current_best_fitness = fitness_scores[current_best_index]

        if current_best_fitness > best_fitness:
            best_fitness = current_best_fitness
            best_individual = population[current_best_index].copy()

        best_fitness_history.append(best_fitness)

        # No need to create another generation after the last evaluation.
        if generation == generations - 1:
            break

        population = create_next_generation(
            population,
            fitness_scores,
            population_size,
            mutation_rate
        )

    elapsed_time = time.perf_counter() - start_time

    best_bins, valid = decode_individual(
        best_individual, items, bin_capacity, max_bins
    )

    return {
        "bins": best_bins,
        "num_bins": len(best_bins),
        "valid": valid,
        "fitness": best_fitness,
        "fitness_history": best_fitness_history,
        "elapsed_time": elapsed_time
    }


def validate_inputs(
    items: List[int],
    bin_capacity: int,
    max_bins: int,
    population_size: int,
    generations: int,
    mutation_rate: float
) -> None:

    if not items:
        raise ValueError("The items list cannot be empty.")

    if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in items):
        raise ValueError("All item sizes must be positive integers.")

    if not isinstance(bin_capacity, int) or isinstance(bin_capacity, bool) or bin_capacity <= 0:
        raise ValueError("Bin capacity must be a positive integer.")

    if not isinstance(max_bins, int) or isinstance(max_bins, bool) or max_bins <= 0:
        raise ValueError("Maximum number of bins must be a positive integer.")

    if any(item > bin_capacity for item in items):
        raise ValueError("An item cannot be larger than the bin capacity.")

    if sum(items) > max_bins * bin_capacity:
        raise ValueError("The items cannot fit within the available number of bins.")

    if not isinstance(population_size, int) or isinstance(population_size, bool) or population_size < 2:
        raise ValueError("Population size must be an integer of at least 2.")

    if not isinstance(generations, int) or isinstance(generations, bool) or generations < 1:
        raise ValueError("Generations must be a positive integer.")

    if not isinstance(mutation_rate, (int, float)) or isinstance(mutation_rate, bool) or not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1.")


def create_individual(items: List[int]) -> List[int]:
    return random.sample(range(len(items)), len(items))


def create_population(items: List[int], population_size: int) -> List[List[int]]:

    population = []

    for _ in range(population_size):
        individual = create_individual(items)
        population.append(individual)

    return population


def decode_individual(
    individual: List[int],
    items: List[int],
    bin_capacity: int,
    max_bins: int
) -> Tuple[List[List[int]], bool]:

    bins = []

    for item_index in individual:

        item_size = items[item_index]
        placed = False

        for bin in bins:
            if sum(bin) + item_size <= bin_capacity:
                bin.append(item_size)
                placed = True
                break

        if not placed:
            if len(bins) < max_bins:
                bins.append([item_size])
            else:
                return bins, False

    return bins, True


def calculate_fitness(
    individual: List[int],
    items: List[int],
    bin_capacity: int,
    max_bins: int
) -> float:

    bins, valid = decode_individual(
        individual, items, bin_capacity, max_bins
    )

    if not valid:
        return 0

    return 1 / (1 + len(bins))


def evaluate_population(
    population: List[List[int]],
    items: List[int],
    bin_capacity: int,
    max_bins: int
) -> List[float]:

    fitness_scores = []

    for individual in population:

        fitness = calculate_fitness(
            individual, items, bin_capacity, max_bins
        )

        fitness_scores.append(fitness)

    return fitness_scores


def select_parents(
    population: List[List[int]],
    fitness_scores: List[float],
    num_parents: int,
    tournament_size: int = 2
) -> List[List[int]]:

    parents = []

    for _ in range(num_parents):

        contestants = random.sample(
            list(zip(population, fitness_scores)),
            tournament_size
        )

        winner = max(contestants, key=lambda x: x[1])

        parents.append(winner[0])

    return parents


def order_crossover(
    parent1: List[int],
    parent2: List[int]
) -> List[int]:

    size = len(parent1)

    if size < 2:
        return parent1.copy()

    start, end = sorted(random.sample(range(size), 2))

    child = [-1] * size

    child[start:end + 1] = parent1[start:end + 1]

    current_position = (end + 1) % size

    for gene in parent2:

        if gene not in child:

            while child[current_position] != -1:
                current_position = (current_position + 1) % size

            child[current_position] = gene

    return child


def swap_mutation(individual: List[int]) -> List[int]:

    mutated = individual.copy()

    if len(mutated) < 2:
        return mutated

    pos1, pos2 = random.sample(range(len(mutated)), 2)

    mutated[pos1], mutated[pos2] = mutated[pos2], mutated[pos1]

    return mutated


def create_next_generation(
    population: List[List[int]],
    fitness_scores: List[float],
    population_size: int,
    mutation_rate: float = 0.05
) -> List[List[int]]:

    next_generation = []

    best_index = fitness_scores.index(max(fitness_scores))
    next_generation.append(population[best_index].copy())

    parents = select_parents(
        population,
        fitness_scores,
        population_size
    )

    while len(next_generation) < population_size:

        parent1, parent2 = random.sample(parents, 2)

        child = order_crossover(parent1, parent2)

        if random.random() < mutation_rate:
            child = swap_mutation(child)

        next_generation.append(child)

    return next_generation


def plot_fitness_history(fitness_history: List[float]):

    plt.plot(fitness_history)

    plt.xlabel("Generation")
    plt.ylabel("Best Fitness So Far")
    plt.title("Genetic Algorithm Progress")

    plt.show()


if __name__ == "__main__":

    items = [6, 4, 5, 3, 2]

    result = genetic_algorithm(
        items=items,
        bin_capacity=10,
        max_bins=3,
        population_size=10,
        generations=50,
        mutation_rate=0.05
    )

    print("Valid:", result["valid"])
    print("Bins:", result["bins"])
    print("Number of bins:", result["num_bins"])
    print("Fitness:", result["fitness"])
    print("Elapsed time:", result["elapsed_time"])

    plot_fitness_history(result["fitness_history"])
