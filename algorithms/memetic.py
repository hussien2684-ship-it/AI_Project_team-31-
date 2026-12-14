
import random
import time
from typing import List, Dict, Any

from .genetic_algorithm import (
    validate_inputs,
    create_population,
    decode_individual,
    calculate_fitness,
    evaluate_population,
    select_parents,
    order_crossover,
    swap_mutation
)


def local_search(
    individual: List[int],
    items: List[int],
    bin_capacity: int,
    max_bins: int,
    max_iterations: int = 50
) -> List[int]:
    """
    Improve an individual using best-improvement hill climbing.

    Neighbors are created by swapping two item indexes.
    The best improving neighbor is selected in each iteration.
    """

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 0
    ):
        raise ValueError(
            "Max iterations must be a non-negative integer."
        )

    current = individual.copy()

    current_fitness = calculate_fitness(
        current,
        items,
        bin_capacity,
        max_bins
    )

    for _ in range(max_iterations):

        best_neighbor = current.copy()
        best_neighbor_fitness = current_fitness

        for i in range(len(current) - 1):

            for j in range(i + 1, len(current)):

                neighbor = current.copy()

                neighbor[i], neighbor[j] = (
                    neighbor[j],
                    neighbor[i]
                )

                neighbor_fitness = calculate_fitness(
                    neighbor,
                    items,
                    bin_capacity,
                    max_bins
                )

                if neighbor_fitness > best_neighbor_fitness:
                    best_neighbor = neighbor
                    best_neighbor_fitness = neighbor_fitness

        if best_neighbor_fitness <= current_fitness:
            break

        current = best_neighbor
        current_fitness = best_neighbor_fitness

    return current


def create_next_generation_memetic(
    population: List[List[int]],
    fitness_scores: List[float],
    population_size: int,
    items: List[int],
    bin_capacity: int,
    max_bins: int,
    mutation_rate: float = 0.05,
    local_search_rate: float = 0.30,
    local_search_iterations: int = 50
) -> List[List[int]]:
    """
    Create a new generation using GA operators and local search.
    """

    if (
        not isinstance(mutation_rate, (int, float))
        or isinstance(mutation_rate, bool)
        or not 0 <= mutation_rate <= 1
    ):
        raise ValueError(
            "Mutation rate must be between 0 and 1."
        )

    if (
        not isinstance(local_search_rate, (int, float))
        or isinstance(local_search_rate, bool)
        or not 0 <= local_search_rate <= 1
    ):
        raise ValueError(
            "Local search rate must be between 0 and 1."
        )

    if (
        not isinstance(local_search_iterations, int)
        or isinstance(local_search_iterations, bool)
        or local_search_iterations < 0
    ):
        raise ValueError(
            "Local search iterations must be a non-negative integer."
        )

    if len(population) != len(fitness_scores):
        raise ValueError(
            "Population and fitness scores must have the same length."
        )

    if len(population) < 2:
        raise ValueError(
            "Population must contain at least two individuals."
        )

    if population_size < 2:
        raise ValueError(
            "Population size must be at least 2."
        )

    next_generation = []

    # Preserve the best individual (elitism).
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

        if random.random() < local_search_rate:
            child = local_search(
                child,
                items,
                bin_capacity,
                max_bins,
                local_search_iterations
            )

        next_generation.append(child)

    return next_generation


def memetic_algorithm(
    items: List[int],
    bin_capacity: int,
    max_bins: int,
    population_size: int,
    generations: int,
    mutation_rate: float = 0.05,
    local_search_rate: float = 0.30,
    local_search_iterations: int = 50
) -> Dict[str, Any]:
    """
    Solve the Bin Packing Problem using a Memetic Algorithm.

    The algorithm combines:
    - Genetic Algorithm population evolution.
    - Local search using best-improvement hill climbing.
    """

    validate_inputs(
        items,
        bin_capacity,
        max_bins,
        population_size,
        generations,
        mutation_rate
    )

    if (
        not isinstance(local_search_rate, (int, float))
        or isinstance(local_search_rate, bool)
        or not 0 <= local_search_rate <= 1
    ):
        raise ValueError(
            "Local search rate must be between 0 and 1."
        )

    if (
        not isinstance(local_search_iterations, int)
        or isinstance(local_search_iterations, bool)
        or local_search_iterations < 0
    ):
        raise ValueError(
            "Local search iterations must be a non-negative integer."
        )

    start_time = time.perf_counter()

    population = create_population(
        items,
        population_size
    )

    best_fitness_history = []

    best_individual = None
    best_fitness = 0.0

    for generation in range(generations):

        fitness_scores = evaluate_population(
            population,
            items,
            bin_capacity,
            max_bins
        )

        # Find the best individual in the current population.
        generation_best_index = fitness_scores.index(
            max(fitness_scores)
        )

        generation_best_fitness = fitness_scores[
            generation_best_index
        ]

        # Preserve the best solution found across all generations.
        if generation_best_fitness > best_fitness:

            best_fitness = generation_best_fitness

            best_individual = population[
                generation_best_index
            ].copy()

        # Record the best fitness found so far.
        best_fitness_history.append(best_fitness)

        # No need to create another generation after the last one.
        if generation == generations - 1:
            break

        population = create_next_generation_memetic(
            population=population,
            fitness_scores=fitness_scores,
            population_size=population_size,
            items=items,
            bin_capacity=bin_capacity,
            max_bins=max_bins,
            mutation_rate=mutation_rate,
            local_search_rate=local_search_rate,
            local_search_iterations=local_search_iterations
        )

    elapsed_time = time.perf_counter() - start_time

    best_bins, valid = decode_individual(
        best_individual,
        items,
        bin_capacity,
        max_bins
    )

    return {
        "bins": best_bins,
        "num_bins": len(best_bins),
        "valid": valid,
        "fitness": best_fitness,
        "fitness_history": best_fitness_history,
        "elapsed_time": elapsed_time
    }


if __name__ == "__main__":

    items = [6, 4, 5, 3, 2]

    result = memetic_algorithm(
        items=items,
        bin_capacity=10,
        max_bins=3,
        population_size=10,
        generations=50,
        mutation_rate=0.05,
        local_search_rate=0.30,
        local_search_iterations=50
    )

    print("Valid:", result["valid"])
    print("Bins:", result["bins"])
    print("Number of bins:", result["num_bins"])
    print("Fitness:", result["fitness"])
    print("Elapsed time:", result["elapsed_time"])
    print("Generations completed:", len(result["fitness_history"]))
