
import csv
import random
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from .genetic_algorithm import genetic_algorithm


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"
IMAGES_DIR = RESULTS_DIR / "images"
TABLES_DIR = RESULTS_DIR / "tables"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

ITEMS = [7, 6, 5, 4, 3, 2, 8, 2, 4, 6, 1, 5]

BIN_CAPACITY = 10

# Allow a little room above the theoretical minimum.
MAX_BINS = 8

REPETITIONS = 3

BASE_POPULATION_SIZE = 50
BASE_GENERATIONS = 100
BASE_MUTATION_RATE = 0.05


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_csv(filename, rows):
    """Save experiment results as a CSV file."""

    if not rows:
        return

    file_path = TABLES_DIR / filename

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {file_path}")


def run_experiment(
    population_size,
    generations,
    mutation_rate,
    seed
):
    """Run one GA experiment and return its results."""

    random.seed(seed)

    result = genetic_algorithm(
        items=ITEMS,
        bin_capacity=BIN_CAPACITY,
        max_bins=MAX_BINS,
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate
    )

    return result


def summarize_results(rows, parameter):
    """Calculate average performance for each parameter value."""

    grouped = {}

    for row in rows:
        value = row[parameter]
        grouped.setdefault(value, []).append(row)

    summaries = []

    for value, group in grouped.items():

        valid_runs = [
            row for row in group
            if row["valid"]
        ]

        summaries.append({
            parameter: value,

            "average_fitness": mean(
                row["fitness"] for row in group
            ),

            "average_bins": (
                mean(row["num_bins"] for row in valid_runs)
                if valid_runs else None
            ),

            "average_time": mean(
                row["elapsed_time"] for row in group
            ),

            "success_rate": (
                len(valid_runs) / len(group)
            ) * 100
        })

    return summaries


def save_comparison_graph(
    summaries,
    parameter,
    metric,
    x_label,
    y_label,
    title,
    filename
):
    """Create and save a parameter comparison graph."""

    x_values = [
        str(row[parameter])
        for row in summaries
    ]

    y_values = [
        row[metric]
        for row in summaries
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        x_values,
        y_values,
        marker="o",
        linewidth=2
    )

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    file_path = IMAGES_DIR / filename

    plt.savefig(file_path, dpi=300)
    plt.close()

    print(f"Saved graph: {file_path}")


# ============================================================
# EXPERIMENT 1: POPULATION SIZE
# ============================================================

def experiment_population_size():

    print("\nExperiment 1: Population Size")

    population_sizes = [20, 50, 100]

    rows = []

    for population_size in population_sizes:

        print(f"\nTesting population size: {population_size}")

        for trial in range(1, REPETITIONS + 1):

            result = run_experiment(
                population_size=population_size,
                generations=BASE_GENERATIONS,
                mutation_rate=BASE_MUTATION_RATE,
                seed=100 + population_size + trial
            )

            rows.append({
                "population_size": population_size,
                "trial": trial,
                "generations": BASE_GENERATIONS,
                "mutation_rate": BASE_MUTATION_RATE,
                "fitness": result["fitness"],
                "num_bins": result["num_bins"],
                "valid": result["valid"],
                "elapsed_time": result["elapsed_time"]
            })

            print(
                f"Trial {trial}: "
                f"Fitness={result['fitness']:.4f}, "
                f"Bins={result['num_bins']}, "
                f"Time={result['elapsed_time']:.4f}s"
            )

    save_csv("ga_population_size.csv", rows)

    summaries = summarize_results(
        rows,
        "population_size"
    )

    save_csv(
        "ga_population_size_summary.csv",
        summaries
    )

    save_comparison_graph(
        summaries,
        "population_size",
        "average_fitness",
        "Population Size",
        "Average Fitness",
        "GA: Population Size vs Fitness",
        "ga_population_fitness.png"
    )

    save_comparison_graph(
        summaries,
        "population_size",
        "average_time",
        "Population Size",
        "Average Execution Time (seconds)",
        "GA: Population Size vs Execution Time",
        "ga_population_time.png"
    )


# ============================================================
# EXPERIMENT 2: MUTATION RATE
# ============================================================

def experiment_mutation_rate():

    print("\nExperiment 2: Mutation Rate")

    mutation_rates = [0.01, 0.05, 0.10]

    rows = []

    for mutation_rate in mutation_rates:

        print(f"\nTesting mutation rate: {mutation_rate}")

        for trial in range(1, REPETITIONS + 1):

            result = run_experiment(
                population_size=BASE_POPULATION_SIZE,
                generations=BASE_GENERATIONS,
                mutation_rate=mutation_rate,
                seed=200 + int(mutation_rate * 1000) + trial
            )

            rows.append({
                "mutation_rate": mutation_rate,
                "trial": trial,
                "population_size": BASE_POPULATION_SIZE,
                "generations": BASE_GENERATIONS,
                "fitness": result["fitness"],
                "num_bins": result["num_bins"],
                "valid": result["valid"],
                "elapsed_time": result["elapsed_time"]
            })

            print(
                f"Trial {trial}: "
                f"Fitness={result['fitness']:.4f}, "
                f"Bins={result['num_bins']}, "
                f"Time={result['elapsed_time']:.4f}s"
            )

    save_csv("ga_mutation_rate.csv", rows)

    summaries = summarize_results(
        rows,
        "mutation_rate"
    )

    save_csv(
        "ga_mutation_rate_summary.csv",
        summaries
    )

    save_comparison_graph(
        summaries,
        "mutation_rate",
        "average_fitness",
        "Mutation Rate",
        "Average Fitness",
        "GA: Mutation Rate vs Fitness",
        "ga_mutation_fitness.png"
    )

    save_comparison_graph(
        summaries,
        "mutation_rate",
        "average_time",
        "Mutation Rate",
        "Average Execution Time (seconds)",
        "GA: Mutation Rate vs Execution Time",
        "ga_mutation_time.png"
    )


# ============================================================
# EXPERIMENT 3: NUMBER OF GENERATIONS
# ============================================================

def experiment_generations():

    print("\nExperiment 3: Number of Generations")

    generation_counts = [50, 100, 200]

    rows = []

    for generations in generation_counts:

        print(f"\nTesting generations: {generations}")

        for trial in range(1, REPETITIONS + 1):

            result = run_experiment(
                population_size=BASE_POPULATION_SIZE,
                generations=generations,
                mutation_rate=BASE_MUTATION_RATE,
                seed=300 + generations + trial
            )

            rows.append({
                "generations": generations,
                "trial": trial,
                "population_size": BASE_POPULATION_SIZE,
                "mutation_rate": BASE_MUTATION_RATE,
                "fitness": result["fitness"],
                "num_bins": result["num_bins"],
                "valid": result["valid"],
                "elapsed_time": result["elapsed_time"]
            })

            print(
                f"Trial {trial}: "
                f"Fitness={result['fitness']:.4f}, "
                f"Bins={result['num_bins']}, "
                f"Time={result['elapsed_time']:.4f}s"
            )

    save_csv("ga_generations.csv", rows)

    summaries = summarize_results(
        rows,
        "generations"
    )

    save_csv(
        "ga_generations_summary.csv",
        summaries
    )

    save_comparison_graph(
        summaries,
        "generations",
        "average_fitness",
        "Number of Generations",
        "Average Fitness",
        "GA: Generations vs Fitness",
        "ga_generations_fitness.png"
    )

    save_comparison_graph(
        summaries,
        "generations",
        "average_time",
        "Number of Generations",
        "Average Execution Time (seconds)",
        "GA: Generations vs Execution Time",
        "ga_generations_time.png"
    )


# ============================================================
# EXPERIMENT 4: FITNESS OVER GENERATIONS
# ============================================================

def experiment_fitness_history():

    print("\nExperiment 4: Fitness Over Generations")

    fitness_histories = []

    for trial in range(1, REPETITIONS + 1):

        result = run_experiment(
            population_size=BASE_POPULATION_SIZE,
            generations=BASE_GENERATIONS,
            mutation_rate=BASE_MUTATION_RATE,
            seed=400 + trial
        )

        fitness_histories.append(
            result["fitness_history"]
        )

    # Average fitness at each generation.
    average_history = []

    for generation in range(BASE_GENERATIONS):

        values = [
            history[generation]
            for history in fitness_histories
            if generation < len(history)
        ]

        if values:
            average_history.append(mean(values))

    plt.figure(figsize=(10, 5))

    plt.plot(
        range(1, len(average_history) + 1),
        average_history,
        linewidth=2,
        label="Average Best Fitness"
    )

    plt.title("Genetic Algorithm Fitness Over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")

    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    file_path = IMAGES_DIR / "ga_fitness_history.png"

    plt.savefig(file_path, dpi=300)
    plt.close()

    print(f"Saved graph: {file_path}")

    # Save the average fitness history as a CSV table.
    history_rows = [
        {
            "generation": generation + 1,
            "average_best_fitness": fitness
        }
        for generation, fitness in enumerate(average_history)
    ]

    save_csv("ga_fitness_history.csv", history_rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("GENETIC ALGORITHM EXPERIMENTS")
    print("=" * 60)

    print("\nTest dataset:", ITEMS)
    print("Bin capacity:", BIN_CAPACITY)
    print("Maximum bins:", MAX_BINS)
    print("Repetitions:", REPETITIONS)

    experiment_population_size()

    experiment_mutation_rate()

    experiment_generations()

    experiment_fitness_history()

    print("\n" + "=" * 60)
    print("ALL GA EXPERIMENTS COMPLETED")
    print("=" * 60)

    print("\nImages:", IMAGES_DIR)
    print("Tables:", TABLES_DIR)


if __name__ == "__main__":
    main()
