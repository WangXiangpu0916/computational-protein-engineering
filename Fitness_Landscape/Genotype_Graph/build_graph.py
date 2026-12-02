"""Build the single-substitution graph of the full ACDEFG NK landscapes."""

import argparse
import csv
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

ALPHABET = "ACDEFG"
SEQUENCE_LENGTH = 6
COLUMNS = ("sequence", "fitness_k0", "fitness_k3", "hamming_distance")


def read_nodes(path, alphabet=ALPHABET):
    nodes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            seq = row["sequence"]
            if seq in nodes:
                raise ValueError(f"Duplicate node: {seq}")
            if len(seq) != SEQUENCE_LENGTH or any(aa not in alphabet for aa in seq):
                raise ValueError(f"Sequence outside the {alphabet} sequence space: {seq}")
            nodes[seq] = {col: row[col] for col in COLUMNS}
    if len(nodes) != len(alphabet) ** SEQUENCE_LENGTH:
        raise ValueError(f"Incomplete {alphabet} sequence space: found {len(nodes)} nodes")
    return nodes


def single_mutation_edges(nodes, alphabet=ALPHABET):
    edges = []
    for source in sorted(nodes):
        for pos, aa in enumerate(source):
            for replacement in alphabet:
                # The smaller sequence owns the undirected edge.
                if aa < replacement:
                    target = source[:pos] + replacement + source[pos + 1:]
                    edges.append((source, target))
    return edges


def check_graph(nodes, edges, alphabet=ALPHABET):
    neighbors = {seq: set() for seq in nodes}
    for source, target in edges:
        if source not in nodes or target not in nodes:
            raise ValueError(f"Unknown endpoint: {source}, {target}")
        if source >= target or target in neighbors[source]:
            raise ValueError(f"Self-loop, reversed or repeated edge: {source}, {target}")
        if sum(a != b for a, b in zip(source, target)) != 1:
            raise ValueError(f"Edge differs at more than one site: {source}, {target}")
        neighbors[source].add(target)
        neighbors[target].add(source)

    degree = SEQUENCE_LENGTH * (len(alphabet) - 1)
    if len(edges) != len(nodes) * degree // 2 or any(len(n) != degree for n in neighbors.values()):
        raise ValueError("Unexpected number of edges or node degree")

    start = next(iter(nodes))
    visited, pending = {start}, [start]
    while pending:
        new = neighbors[pending.pop()] - visited
        visited.update(new)
        pending.extend(new)
    if len(visited) != len(nodes):
        raise ValueError("Disconnected graph")
    return neighbors


def main():
    folder = Path(__file__).resolve().parent
    nodes = read_nodes(folder.parent / "NK_Prediction" / "aligned_landscapes.csv")
    edges = single_mutation_edges(nodes)
    neighbors = check_graph(nodes, edges)
    fitness = {seq: (Decimal(r["fitness_k0"]), Decimal(r["fitness_k3"])) for seq, r in nodes.items()}

    with (folder / "nodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*COLUMNS, "degree"))
        writer.writeheader()
        for seq in sorted(nodes):
            writer.writerow({**nodes[seq], "degree": len(neighbors[seq])})
    with TemporaryDirectory(dir=folder) as temp:
        edge_file = Path(temp) / "edges.csv"
        with edge_file.open("w", encoding="utf-8", newline="") as stream, localcontext() as ctx:
            ctx.prec = 64  # Squaring the source decimals can exceed the default 28 digits.
            writer = csv.writer(stream)
            writer.writerow(("source", "target", "abs_delta_fitness_k0", "abs_delta_fitness_k3",
                             "squared_delta_fitness_k0", "squared_delta_fitness_k3"))
            for source, target in edges:
                k0, k3 = fitness[source]
                other_k0, other_k3 = fitness[target]
                d0, d3 = abs(k0 - other_k0), abs(k3 - other_k3)
                writer.writerow((source, target, d0, d3, d0 * d0, d3 * d3))
        edge_file.replace(folder / "edges.csv")
    print(f"{len(nodes):,} nodes, {len(edges):,} undirected edges, "
          f"degree {len(neighbors[next(iter(nodes))])}, 1 connected component")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Build the full graph (default)")
    parser.parse_args()
    main()
