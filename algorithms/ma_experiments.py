
import csv
import random
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from .memetic import memetic_algorithm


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

# Same dataset used in GA experiments for fair comparison.
ITEMS = [7, 6, 5, 4, 3, 2, 8, 2, 4, 6, 1, 5]

BIN_CAPACITY = 10
MAX_BINS = 8

REPETITIONS = 3

BASE_POPULATION_SIZE = 50
BASE_GENERATIONS = 100
BASE_MUTATION_RATE = 0.05

BASE_LOCAL_SEARCH_RATE = 0.30
BASE_LOCAL_SEARCH_ITERATIONS = 30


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
    local_search_rate,
    local_search_iterations,
    seed
):
    """Run one MA experiment and return its results."""

    random.seed(seed)

    result = memetic_algorithm(
        items=ITEMS,
        bin_capacity=BIN_CAPACITY,
        max_bins=MAX_BINS,
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        local_search_rate=local_search_rate,
        local_search_iterations=local_search_iterations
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


def run_parameter_experiment(
    parameter_name,
    parameter_values,
    filename,
    fitness_graph,
    time_graph,
    x_label,
    title_prefix,
    seed_offset
):
    """
    Run an experiment by changing one parameter
    while keeping the other parameters fixed.
    """

    print(f"\nExperiment: {parameter_name}")

    rows = []

    for value_index, value in enumerate(parameter_values):

        print(f"\nTesting {parameter_name}: {value}")

        for trial in range(1, REPETITIONS + 1):

            settings = {
                "population_size": BASE_POPULATION_SIZE,
                "generations": BASE_GENERATIONS,
                "mutation_rate": BASE_MUTATION_RATE,
                "local_search_rate": BASE_LOCAL_SEARCH_RATE,
                "local_search_iterations": BASE_LOCAL_SEARCH_ITERATIONS
            }

            settings[parameter_name] = value

            result = run_experiment(
                population_size=settings["population_size"],
                generations=settings["generations"],
                mutation_rate=settings["mutation_rate"],
                local_search_rate=settings["local_search_rate"],
                local_search_iterations=settings["local_search_iterations"],
                seed=seed_offset + value_index * 10 + trial
            )

            rows.append({
                parameter_name: value,
                "trial": trial,
                "population_size": settings["population_size"],
                "generations": settings["generations"],
                "mutation_rate": settings["mutation_rate"],
                "local_search_rate": settings["local_search_rate"],
                "local_search_iterations": settings["local_search_iterations"],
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

    save_csv(filename, rows)

    summaries = summarize_results(
        rows,
        parameter_name
    )

    summary_filename = filename.replace(
        ".csv",
        "_summary.csv"
    )

    save_csv(summary_filename, summaries)

    save_comparison_graph(
        summaries,
        parameter_name,
        "average_fitness",
        x_label,
        "Average Fitness",
        f"{title_prefix}: {x_label} vs Fitness",
        fitness_graph
    )

    save_comparison_graph(
        summaries,
        parameter_name,
        "average_time",
        x_label,
        "Average Execution Time (seconds)",
        f"{title_prefix}: {x_label} vs Execution Time",
        time_graph
    )


# ============================================================
# EXPERIMENT 1: POPULATION SIZE
# ============================================================

def experiment_population_size():

    run_parameter_experiment(
        parameter_name="population_size",
        parameter_values=[20, 50, 100],
        filename="ma_population_size.csv",
        fitness_graph="ma_population_fitness.png",
        time_graph="ma_population_time.png",
        x_label="Population Size",
        title_prefix="MA",
        seed_offset=100
    )


# ============================================================
# EXPERIMENT 2: MUTATION RATE
# ============================================================

def experiment_mutation_rate():

    run_parameter_experiment(
        parameter_name="mutation_rate",
        parameter_values=[0.01, 0.05, 0.10],
        filename="ma_mutation_rate.csv",
        fitness_graph="ma_mutation_fitness.png",
        time_graph="ma_mutation_time.png",
        x_label="Mutation Rate",
        title_prefix="MA",
        seed_offset=200
    )


# ============================================================
# EXPERIMENT 3: NUMBER OF GENERATIONS
# ============================================================

def experiment_generations():

    run_parameter_experiment(
        parameter_name="generations",
        parameter_values=[50, 100, 200],
        filename="ma_generations.csv",
        fitness_graph="ma_generations_fitness.png",
        time_graph="ma_generations_time.png",
        x_label="Number of Generations",
        title_prefix="MA",
        seed_offset=300
    )


# ============================================================
# EXPERIMENT 4: LOCAL SEARCH RATE
# ============================================================

def experiment_local_search_rate():

    run_parameter_experiment(
        parameter_name="local_search_rate",
        parameter_values=[0.10, 0.30, 0.50],
        filename="ma_local_search_rate.csv",
        fitness_graph="ma_local_rate_fitness.png",
        time_graph="ma_local_rate_time.png",
        x_label="Local Search Rate",
        title_prefix="MA",
        seed_offset=400
    )


# ============================================================
# EXPERIMENT 5: LOCAL SEARCH ITERATIONS
# ============================================================

def experiment_local_search_iterations():

    run_parameter_experiment(
        parameter_name="local_search_iterations",
        parameter_values=[10, 30, 50],
        filename="ma_local_search_iterations.csv",
        fitness_graph="ma_local_iterations_fitness.png",
        time_graph="ma_local_iterations_time.png",
        x_label="Local Search Iterations",
        title_prefix="MA",
        seed_offset=500
    )


# ============================================================
# EXPERIMENT 6: FITNESS OVER GENERATIONS
# ============================================================

def experiment_fitness_history():

    print("\nExperiment: Fitness Over Generations")

    fitness_histories = []

    for trial in range(1, REPETITIONS + 1):

        result = run_experiment(
            population_size=BASE_POPULATION_SIZE,
            generations=BASE_GENERATIONS,
            mutation_rate=BASE_MUTATION_RATE,
            local_search_rate=BASE_LOCAL_SEARCH_RATE,
            local_search_iterations=BASE_LOCAL_SEARCH_ITERATIONS,
            seed=600 + trial
        )

        fitness_histories.append(
            result["fitness_history"]
        )

    # Calculate average best fitness for each generation.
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

    plt.title("Memetic Algorithm Fitness Over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")

    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    file_path = IMAGES_DIR / "ma_fitness_history.png"

    plt.savefig(file_path, dpi=300)
    plt.close()

    print(f"Saved graph: {file_path}")

    history_rows = [
        {
            "generation": generation + 1,
            "average_best_fitness": fitness
        }
        for generation, fitness in enumerate(average_history)
    ]

    save_csv("ma_fitness_history.csv", history_rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MEMETIC ALGORITHM EXPERIMENTS")
    print("=" * 60)

    print("\nTest dataset:", ITEMS)
    print("Bin capacity:", BIN_CAPACITY)
    print("Maximum bins:", MAX_BINS)
    print("Repetitions:", REPETITIONS)

    experiment_population_size()

    experiment_mutation_rate()

    experiment_generations()

    experiment_local_search_rate()

    experiment_local_search_iterations()

    experiment_fitness_history()

    print("\n" + "=" * 60)
    print("ALL MA EXPERIMENTS COMPLETED")
    print("=" * 60)

    print("\nImages:", IMAGES_DIR)
    print("Tables:", TABLES_DIR)


if __name__ == "__main__":
    main()
