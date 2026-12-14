
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from algorithms.backtracking import backtracking_bin_packing
from algorithms.genetic_algorithm import genetic_algorithm
from algorithms.memetic import memetic_algorithm


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bin Packing Problem Solver",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("📦 Bin Packing Problem Solver")

st.write(
    "Solve the Bin Packing Problem using Backtracking, "
    "Genetic Algorithm, and Memetic Algorithm."
)

st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.header("1. Problem Inputs")

col1, col2 = st.columns(2)

with col1:
    items_input = st.text_input(
        "Item Sizes",
        value="7, 6, 5, 4, 3, 2, 8, 2, 4, 6, 1, 5",
        help="Enter item sizes separated by commas."
    )

with col2:
    capacity = st.number_input(
        "Bin Capacity",
        min_value=1,
        value=10,
        step=1
    )

max_bins = st.number_input(
    "Maximum Number of Bins",
    min_value=1,
    value=8,
    step=1
)


# ============================================================
# ALGORITHM SELECTION
# ============================================================

st.divider()

st.header("2. Algorithm Selection")

selected_algorithms = st.multiselect(
    "Choose the algorithms you want to run:",
    [
        "Backtracking",
        "Genetic Algorithm",
        "Memetic Algorithm"
    ],
    default=[
        "Backtracking",
        "Genetic Algorithm",
        "Memetic Algorithm"
    ]
)


# ============================================================
# GA PARAMETERS
# ============================================================

with st.expander("Genetic Algorithm Parameters"):

    ga_population = st.number_input(
        "GA Population Size",
        min_value=2,
        value=50,
        step=1
    )

    ga_generations = st.number_input(
        "GA Generations",
        min_value=1,
        value=100,
        step=10
    )

    ga_mutation = st.slider(
        "GA Mutation Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )


# ============================================================
# MA PARAMETERS
# ============================================================

with st.expander("Memetic Algorithm Parameters"):

    ma_population = st.number_input(
        "MA Population Size",
        min_value=2,
        value=50,
        step=1
    )

    ma_generations = st.number_input(
        "MA Generations",
        min_value=1,
        value=100,
        step=10
    )

    ma_mutation = st.slider(
        "MA Mutation Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

    ma_local_iterations = st.number_input(
        "Local Search Iterations",
        min_value=1,
        value=30,
        step=5
    )


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_user_inputs():

    try:
        items = [
            int(value.strip())
            for value in items_input.split(",")
            if value.strip()
        ]

    except ValueError:
        st.error("Please enter valid integer item sizes.")
        return None

    if not items:
        st.error("Please enter at least one item.")
        return None

    if any(item <= 0 for item in items):
        st.error("Item sizes must be positive.")
        return None

    if any(item > capacity for item in items):
        st.error(
            "An item cannot be larger than the bin capacity."
        )
        return None

    if sum(items) > max_bins * capacity:
        st.error(
            "The total size of all items exceeds "
            "the available bin capacity."
        )
        return None

    if not selected_algorithms:
        st.error("Please select at least one algorithm.")
        return None

    return items


# ============================================================
# VISUALIZE BIN PACKING SOLUTION
# ============================================================

def visualize_bins(bins, capacity, algorithm_name):

    if not bins:
        st.warning("No valid bin arrangement is available.")
        return

    fig, ax = plt.subplots(figsize=(10, max(2, len(bins) * 0.7)))

    for bin_index, bin_items in enumerate(bins):

        current_position = 0

        for item in bin_items:

            ax.barh(
                bin_index,
                item,
                left=current_position,
                height=0.6
            )

            ax.text(
                current_position + item / 2,
                bin_index,
                str(item),
                ha="center",
                va="center",
                color="black",
                fontsize=10
            )

            current_position += item

        ax.text(
            current_position + 0.15,
            bin_index,
            f"{current_position}/{capacity}",
            va="center"
        )

    ax.set_yticks(range(len(bins)))
    ax.set_yticklabels([
        f"Bin {i + 1}" for i in range(len(bins))
    ])

    ax.set_xlim(0, capacity * 1.25)
    ax.set_xlabel("Used Capacity")
    ax.set_title(f"{algorithm_name} - Bin Arrangement")

    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.invert_yaxis()

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# RUN ALGORITHMS
# ============================================================

def run_selected_algorithms(items):

    results = {}

    with st.spinner("Running selected algorithms..."):

        for algorithm in selected_algorithms:

            try:

                if algorithm == "Backtracking":

                    result = backtracking_bin_packing(
                        items,
                        int(capacity),
                        int(max_bins)
                    )

                elif algorithm == "Genetic Algorithm":

                    result = genetic_algorithm(
                        items=items,
                        bin_capacity=int(capacity),
                        max_bins=int(max_bins),
                        population_size=int(ga_population),
                        generations=int(ga_generations),
                        mutation_rate=float(ga_mutation)
                    )

                elif algorithm == "Memetic Algorithm":

                    result = memetic_algorithm(
                        items=items,
                        bin_capacity=int(capacity),
                        max_bins=int(max_bins),
                        population_size=int(ma_population),
                        generations=int(ma_generations),
                        mutation_rate=float(ma_mutation),

                        # Apply local search to every offspring.
                        local_search_rate=1.0,

                        local_search_iterations=int(
                            ma_local_iterations
                        )
                    )

                results[algorithm] = result

            except Exception as error:
                st.error(f"{algorithm} failed: {error}")

    return results


# ============================================================
# RUN BUTTON
# ============================================================

st.divider()

if st.button("Run Selected Algorithms", type="primary"):

    items = validate_user_inputs()

    if items is not None:

        st.session_state["results"] = run_selected_algorithms(items)
        st.session_state["input_items"] = items
        st.session_state["input_capacity"] = int(capacity)


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "results" in st.session_state:

    results = st.session_state["results"]

    items = st.session_state["input_items"]
    capacity_used = st.session_state["input_capacity"]

    st.divider()

    st.header("3. Algorithm Results")

    comparison_data = []

    for algorithm, result in results.items():

        with st.expander(
            f"{algorithm} Results",
            expanded=True
        ):

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Valid Solution",
                "Yes" if result["valid"] else "No"
            )

            col2.metric(
                "Number of Bins",
                result["num_bins"]
            )

            col3.metric(
                "Fitness",
                f"{result['fitness']:.4f}"
            )

            col4.metric(
                "Execution Time",
                f"{result['elapsed_time']:.6f} s"
            )

            if result["valid"]:

                st.subheader("Bin Arrangement")

                visualize_bins(
                    result["bins"],
                    capacity_used,
                    algorithm
                )

                for index, bin_items in enumerate(result["bins"]):

                    used = sum(bin_items)
                    remaining = capacity_used - used

                    st.write(
                        f"**Bin {index + 1}:** {bin_items} "
                        f"| Used: {used} "
                        f"| Remaining: {remaining}"
                    )

            else:
                st.warning(
                    "The algorithm did not find a valid solution "
                    "within the available bins."
                )

            if algorithm == "Backtracking":

                st.write(
                    f"**Search Nodes:** {result.get('nodes', 'N/A')}"
                )

                st.write(
                    f"**Lower Bound:** "
                    f"{result.get('lower_bound', 'N/A')}"
                )

            else:

                st.write(
                    f"**Generations:** "
                    f"{len(result['fitness_history'])}"
                )

                if result["fitness_history"]:

                    st.subheader("Fitness Over Generations")

                    st.line_chart(
                        pd.DataFrame({
                            "Best Fitness": result["fitness_history"]
                        })
                    )

            comparison_data.append({
                "Algorithm": algorithm,
                "Valid": result["valid"],
                "Number of Bins": result["num_bins"],
                "Fitness": result["fitness"],
                "Execution Time (s)": result["elapsed_time"],
                "Search Nodes": result.get("nodes", "N/A")
            })


    # ========================================================
    # COMPARISON TABLE
    # ========================================================

    st.divider()

    st.header("4. Algorithm Comparison")

    if comparison_data:

        comparison_df = pd.DataFrame(comparison_data)

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        valid_results = [
            (name, result)
            for name, result in results.items()
            if result["valid"]
        ]

        if valid_results:

            best_solution = min(
                valid_results,
                key=lambda x: (
                    x[1]["num_bins"],
                    x[1]["elapsed_time"]
                )
            )

            st.success(
                f"Best solution found: {best_solution[0]} "
                f"using {best_solution[1]['num_bins']} bins."
            )

        st.caption(
            "Fitness is reported by each algorithm. "
            "A valid solution using fewer bins is better. "
            "Execution time measures the algorithm's runtime."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI310 / CS361 - Bin Packing Problem Solver | "
    "Backtracking, Genetic Algorithm, and Memetic Algorithm"
)
