"""List strict local fitness peaks on the saved full NK genotype graph."""

import csv
import statistics
from decimal import Decimal
from pathlib import Path

if __package__:
    from .build_graph import check_graph, read_nodes
else:
    from build_graph import check_graph, read_nodes


def find_peaks(nodes, neighbors, k):
    fitness = {seq: Decimal(row[f"fitness_k{k}"]) for seq, row in nodes.items()}
    peaks = []
    for seq, adjacent in neighbors.items():
        best_neighbor = max(fitness[other] for other in adjacent)
        if fitness[seq] > best_neighbor:
            peaks.append({
                "k": k, "sequence": seq, "fitness": fitness[seq],
                "hamming_distance": nodes[seq]["hamming_distance"], "degree": len(adjacent),
                "max_neighbor_fitness": best_neighbor, "fitness_margin": fitness[seq] - best_neighbor,
            })
    return sorted(peaks, key=lambda row: (-row["fitness"], row["sequence"]))


def peak_summary(k, peaks, node_count):
    values = [float(row["fitness"]) for row in peaks]
    summary = {"k": k, "node_count": node_count, "local_peak_count": len(values),
               "peak_density": len(values) / node_count}
    if values:
        q1, median, q3 = (statistics.quantiles(values, n=4, method="inclusive")
                          if len(values) > 1 else [values[0]] * 3)
        summary.update(fitness_mean=statistics.mean(values), fitness_sd_population=statistics.pstdev(values),
                       fitness_min=min(values), fitness_q1=q1, fitness_median=median, fitness_q3=q3,
                       fitness_max=max(values))
    return summary


def main():
    folder = Path(__file__).resolve().parent / "results"
    nodes = read_nodes(folder / "aligned_landscapes.csv")
    with (folder / "edges.csv").open(encoding="utf-8", newline="") as stream:
        edges = [(r["source"], r["target"]) for r in csv.DictReader(stream)]
    neighbors = check_graph(nodes, edges)
    peaks = []
    counts = []
    for k in (0, 3):
        landscape_peaks = find_peaks(nodes, neighbors, k)
        peaks.extend(landscape_peaks)
        counts.append(peak_summary(k, landscape_peaks, len(nodes)))

    with (folder / "local_peaks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("k", "sequence", "fitness", "hamming_distance",
                                                   "degree", "max_neighbor_fitness", "fitness_margin"))
        writer.writeheader()
        writer.writerows(peaks)
    with (folder / "local_peak_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("k", "node_count", "local_peak_count", "peak_density",
                                                   "fitness_mean", "fitness_sd_population", "fitness_min",
                                                   "fitness_q1", "fitness_median", "fitness_q3", "fitness_max"))
        writer.writeheader()
        writer.writerows(counts)
    for row in counts:
        print(f"K={row['k']}: {row['local_peak_count']} strict local peaks among {len(nodes):,} nodes")


if __name__ == "__main__":
    main()
