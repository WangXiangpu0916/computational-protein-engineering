# NK fitness landscapes

## Research Background

Epistasis makes the fitness effect of a mutation depend on the residues at other sites. A complete NK landscape gives the fitness of every genotype and all its single-mutation neighbours. We used this information to test prediction at increasing mutational distances, count strict local fitness peaks and measure how much of the local roughness ranking survives sparse sampling. [NK model](https://pubmed.ncbi.nlm.nih.gov/2632988/) · [Prediction benchmark and source data](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/)

## Methods

We used replicate 0 at K = 0 and K = 3. Each landscape contains the same 46,656 genotypes, with six positions and six possible residues per position. We matched the landscapes by sequence and measured mutational distance from `AAAAAA`. With random seed 42, we sampled 80% of the single mutants and 80% of the double mutants for training (324 genotypes). The remaining 81 formed the within-distance test set. All 2,500 triple mutants formed the extrapolation set. Ridge regression and a 200-tree random forest used the same positional one-hot encoding and stratified five-fold cross-validation. We selected hyperparameters by mean validation root mean squared error (RMSE). [Source tables](../../raw_data/nk/) · [Training and test indices](results/landscape_splits.npz) · [Model fitting and parameter grids](fit_models.py)

Connecting every pair of genotypes that differ at one position gives 699,840 edges shared by the two landscapes. A strict local peak has higher fitness than all 30 of its neighbours. We defined local roughness as the mean squared fitness difference between a genotype and its observed neighbours.

Each trial sampled 1,000 genotypes. Uniform sampling drew from the full graph without replacement. Clustered sampling chose four parents at random and then selected genotypes in order of Hamming distance to the nearest parent. We repeated each design 40 times. Within each sample, we compared roughness ranks with the full-graph ranks for genotypes with at least one sampled neighbour. The 4,666 roughest genotypes on the full graph served as targets. We recorded how many targets each design sampled and how many appeared in its shortlist, the highest-ranked tenth of genotypes with at least one sampled neighbour. [Single-mutation edges](results/edges.csv) · [Full-graph ranks](results/reference_ranks.csv) · [Individual sampling trials](results/sampling_trials.csv)

**Reproduction.** Run the Python scripts below from this directory with NumPy, pandas, SciPy, scikit-learn and Matplotlib. Both analyses use the sequence table produced in the first step.

| Analysis | Scripts in execution order |
| --- | --- |
| Alignment and encoding | [prepare_landscapes.py](prepare_landscapes.py) |
| Fitness prediction | [split_landscapes.py](split_landscapes.py) → [fit_models.py](fit_models.py) → [compare_models.py](compare_models.py) |
| Topology and sampling | [build_graph.py](build_graph.py) builds the edge table. [compare_edges.py](compare_edges.py) compares fitness differences along edges. [find_local_peaks.py](find_local_peaks.py) and [plot_peak_fitness.py](plot_peak_fitness.py) identify peaks and summarise their heights. [analyze_sampling.py](analyze_sampling.py) evaluates the sampling designs. |

## Results

| K | Model | Within-distance Pearson *r* | Triple-mutant Pearson *r* | Within-distance RMSE | Triple-mutant RMSE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Ridge regression | 1.000 | 1.000 | 5.01 × 10⁻⁹ | 6.12 × 10⁻⁹ |
| 0 | Random forest | 0.921 | 0.958 | 0.0405 | 0.0419 |
| 3 | Ridge regression | 0.493 | 0.203 | 0.1130 | 0.1486 |
| 3 | Random forest | 0.668 | 0.486 | 0.0991 | 0.1310 |

On the additive landscape, single and double mutants were sufficient for ridge regression to estimate the contribution of each position. At K = 3, changing A to C at position six increased fitness by 0.14113 on the `AAAAAA` background and decreased it by 0.03505 on `FAAAAA`. This landscape contained 275 strict local peaks, with a median peak fitness of 0.8523. The sole local peak at K = 0 was also the global maximum. [Ridge metrics](results/ridge/metrics.csv) · [Random forest metrics](results/random_forest/metrics.csv) · [Matched genotype fitness values](results/aligned_landscapes.csv) · [Peak statistics](results/local_peak_counts.csv) · [Figures](figures/)

At K = 3, uniform and clustered sampling captured an average of 102.15 and 101.85 high-roughness targets per trial. Their shortlists identified 16.83 and 56.35 targets, respectively. Among genotypes that could be scored, the median rank correlation with the full graph was 0.305 for uniform sampling and 0.633 for clustered sampling. On average, 52.39% of uniformly sampled genotypes had no sampled neighbour. Every genotype in the clustered samples had at least one. Adding one to the neighbour count in the roughness denominator changed the gap in median rank correlation between designs by less than 0.005 on either landscape. [Target recovery](results/global_recall.csv) · [Neighbour coverage](results/neighbor_coverage.csv) · [Sensitivity to normalisation](results/normalization_sensitivity.csv)

![Agreement with full-graph roughness ranks under uniform and clustered sampling at the same sample size](figures/rank_agreement.png)

## Findings and Limitations

Testing at a greater mutational distance revealed background dependence that was less apparent in the within-distance tests. At a fixed sample size, the two designs reached similar numbers of rough targets. Retaining neighbouring genotypes determined which targets could be scored. Clustered sampling nominated 100 candidates per trial, compared with 48.05 on average under uniform sampling. Target recovery therefore reflects scoring coverage, shortlist size and ranking accuracy.

### Scope of interpretation

Each value of K is represented by one landscape. The 40 trials measure sampling variation within each fixed landscape. Roughness measures the magnitude of fitness differences between neighbours. Peak status depends on the direction of those differences. Each landscape was scaled separately to 0–1, so errors and peak heights are relative to its own fitness range.
