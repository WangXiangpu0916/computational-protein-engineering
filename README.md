# Computational protein engineering

How does the effect of a mutation depend on the surrounding sequence, and how well can sequence alone predict enzyme activity? The studies here use simulated NK landscapes, a four-site GB1 binding assay, and cutinase sequences, phylogenies and published measurements of poly(ethylene terephthalate) (PET) hydrolysis.

## Fitness landscapes and prediction across mutational distances

- **Predicting fitness on NK landscapes.** Ridge regression trained on single and double mutants predicted triple-mutant fitness almost exactly on the additive landscape (K = 0). On the landscape with interacting sites (K = 3), both ridge regression and a random forest made larger errors on triple mutants than on held-out single and double mutants. [NK prediction study](fitness_landscapes/nk/README.md)
- **Counting local fitness peaks.** Enumerating all single-mutation neighbours of the same 46,656 genotypes identified one strict local peak at K = 0 and 275 at K = 3. [Local peak counts](fitness_landscapes/nk/results/local_peak_counts.csv)
- **Sampling local roughness.** At K = 3, uniform sampling and sampling around four parents each captured about 102 high-roughness genotypes per 1,000 sampled. Sampling around parents retained more neighbouring pairs and identified about 56 of those genotypes from the sample, compared with 17 under uniform sampling. [Sampling and recovery rates](fitness_landscapes/nk/results/global_recall.csv)
- **Extrapolating GB1 binding fitness.** Pretrained ESM-2 gave the lowest root mean squared error on held-out single and double mutants in the four-site assay. Positional one-hot encoding gave lower errors than pretrained ESM-2 on both triple and quadruple mutants. [GB1 prediction study](fitness_landscapes/gb1/README.md)

## Ancestral sequence reconstruction in cutinases

- **How tree choice affects ancestral inference.** Reconstructions of the most recent common ancestor of LCC and TfCut2 on published trees 10, 35 and 55 retained 260 common residue positions. The inferred amino acid varied across trees at 10 of them. On tree 35, 26 of 28 mapped experimental alternatives ranked first or second by posterior probability. Alternatives with similar posterior support differed in measured hydrolysis activity. [Ancestral reconstructions and activity measurements](cutinase_asr/README.md)

## Cutinase sequence models and PET hydrolysis

[Model directories, training scripts and saved results](cutinase_models/README.md)

- **Learning residue preferences within the family.** A cutinase Transformer trained from random initial weights recovered 32.31% of masked residues in held-out sequence-similarity groups. A baseline using amino acid frequencies from the training set recovered 10.94%. [Masked language model training and evaluation](cutinase_models/extant_mlm/README.md)
- **Predicting activity from sequence.** Across 195 experimental records, positional one-hot encoding gave the lowest mean root mean squared error when all records for a given sequence were held out together. For the trained family encoder, retaining homologous residue positions gave lower error than averaging over the whole protein. The comparison also includes LASE and ESM-2. [Activity prediction and pooling experiments](cutinase_models/pet_activity/README.md)
- **Comparing training objectives.** Adding masked language modelling to full-encoder activity training reduced positional ridge RMSE from 0.2152 to 0.2088 on identical label budgets. Relative to a permuted-tree control, phylogenetic contrastive learning improved activity ranking while giving almost the same positional RMSE. Positional OHE reached 0.2029. [Training objectives, label budgets and homology-held-out evaluation](cutinase_models/pet_activity/objectives/README.md)
