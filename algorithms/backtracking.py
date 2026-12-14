
import time
import math


def validate_inputs(items, capacity, max_bins):
    """Check that the input values are valid."""

    if not isinstance(items, (list, tuple)) or len(items) == 0:
        raise ValueError("Items must be a non-empty list or tuple.")

    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("Capacity must be a positive integer.")

    if not isinstance(max_bins, int) or isinstance(max_bins, bool) or max_bins <= 0:
        raise ValueError("Maximum number of bins must be a positive integer.")

    for item in items:
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            raise ValueError("Every item must be a positive integer.")

        if item > capacity:
            raise ValueError("An item cannot be larger than the bin capacity.")

    if sum(items) > max_bins * capacity:
        raise ValueError("The items cannot fit within the available number of bins.")


def first_fit(items, capacity):
    """Create an initial solution using the First Fit heuristic."""

    bins = []
    loads = []

    for item in items:
        for j in range(len(bins)):
            if loads[j] + item <= capacity:
                bins[j].append(item)
                loads[j] += item
                break
        else:
            bins.append([item])
            loads.append(item)

    return bins


def backtracking_bin_packing(items, capacity, max_bins):
    """Solve the Bin Packing Problem using Backtracking."""

    validate_inputs(items, capacity, max_bins)

    items = sorted(items, reverse=True)
    n = len(items)

    lower_bound = math.ceil(sum(items) / capacity)

    start_time = time.perf_counter()

    # Get an initial solution using First Fit.
    initial_bins = first_fit(items, capacity)

    # Keep the initial solution only if it respects max_bins.
    if len(initial_bins) <= max_bins:
        best = {
            "bins": initial_bins,
            "count": len(initial_bins)
        }
    else:
        best = {
            "bins": [],
            "count": max_bins + 1
        }

    nodes = 0

    bins = []
    loads = []

    def solve(i):
        nonlocal nodes

        # Stop if the lower bound is achieved.
        if best["bins"] and best["count"] == lower_bound:
            return

        nodes += 1

        # Prune branches that cannot improve the current best solution.
        if len(bins) >= best["count"]:
            return

        # All items have been placed: save the improved solution.
        if i == n:
            best["count"] = len(bins)
            best["bins"] = [b[:] for b in bins]
            return

        item = items[i]

        # Avoid trying bins that have the same current load.
        tried_loads = set()

        # Try placing the item in each existing bin.
        for j in range(len(bins)):
            if loads[j] + item <= capacity:

                if loads[j] in tried_loads:
                    continue

                tried_loads.add(loads[j])

                bins[j].append(item)
                loads[j] += item

                solve(i + 1)

                # Undo the placement (backtracking).
                bins[j].pop()
                loads[j] -= item

        # Try creating a new bin, but never exceed max_bins.
        if len(bins) < max_bins and len(bins) + 1 < best["count"]:
            bins.append([item])
            loads.append(item)

            solve(i + 1)

            # Undo the new bin (backtracking).
            bins.pop()
            loads.pop()

    solve(0)

    elapsed_time = time.perf_counter() - start_time

    valid = len(best["bins"]) > 0

    if valid:
        num_bins = best["count"]
        fitness = 1 / (1 + num_bins)
    else:
        num_bins = 0
        fitness = 0

    return {
        "bins": best["bins"],
        "num_bins": num_bins,
        "valid": valid,
        "fitness": fitness,
        "fitness_history": [],
        "elapsed_time": elapsed_time,
        "nodes": nodes,
        "lower_bound": lower_bound
    }


if __name__ == "__main__":
    items = [6, 4, 5, 3, 2]
    capacity = 10
    max_bins = 3

    result = backtracking_bin_packing(
        items,
        capacity,
        max_bins
    )

    print("Valid:", result["valid"])
    print("Bins:", result["bins"])
    print("Number of bins:", result["num_bins"])
    print("Fitness:", result["fitness"])
    print("Elapsed time:", result["elapsed_time"])
    print("Nodes explored:", result["nodes"])
    print("Lower bound:", result["lower_bound"])
