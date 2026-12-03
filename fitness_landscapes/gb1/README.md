# Fitness extrapolation on GB1

## Research Background

The four-site GB1 binding assay provides measured fitness values from single through quadruple mutants. We trained models on single and double mutants and tested them both at the training distances and on more distant combinations. Comparing the same architecture with random and pretrained weights shows how the value of pretraining changes with mutational distance. [Original experiment](https://doi.org/10.7554/eLife.16965) · [Prediction benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/)

## Methods

We used the GB1 fitness table released by Sandhu et al. in `nk-ml`. Fitness measures the enrichment of each sequence after IgG-Fc selection relative to its abundance before selection, normalised to 1 for the wild type. Both folding and binding contribute to the readout. The released table reports values on a linear scale and includes zeros. Equation 2 in section 5.2 of the benchmark paper describes a logarithmic formulation. Matching all 149,361 labels by variant to the experimental supplement from Wu et al. gave a maximum absolute difference of 1.78 × 10⁻¹⁵. All errors below use the units of the released table. [Wu et al., 2016](https://elifesciences.org/articles/16965) · [Sandhu et al., methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/) · [Source files and checksums](../../raw_data/GB1/README.md)

The model input was the 56-residue GB1 assay domain, with Q at position 2. We inserted each four-letter variant at positions 39, 40, 41 and 54 of the common sequence background (wild type V, D, G and V) and verified each full sequence's Hamming distance from the wild type. Of 160,000 possible combinations, 10,639 lacked a measured fitness and were excluded from sampling. We retained all 29,477 measured zeros. [Wild-type FASTA](../../raw_data/GB1/reference.fasta) · [Preprocessing](prepare.py) · [Counts by mutational distance](results/landscape_summary.csv)

| Distance from wild type | Possible variants | Measured | Missing | Measured zeros | Median fitness |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | 0 | 1.00000 |
| 1 | 76 | 76 | 0 | 0 | 0.12244 |
| 2 | 2,166 | 2,091 | 75 | 269 | 0.01867 |
| 3 | 27,436 | 26,019 | 1,417 | 4,079 | 0.00479 |
| 4 | 130,321 | 121,174 | 9,147 | 25,129 | 0.00317 |

All three representations used the same data split. The NK benchmark's splitting function assigned 80% of each of the single- and double-mutant groups to training and 20% to testing. We sampled 2,000 measured variants uniformly without replacement from each of the triple- and quadruple-mutant groups. The wild type served as a reference for distances and figures. Positional one-hot encoding used 20 features per residue and 1,120 per sequence. Both ESM-2 encoders processed the full 56-residue sequence. Averaging the 56 final-layer residue vectors after excluding special tokens and padding gave 320 features. The encoders shared a tokenizer and six-layer architecture, with frozen parameters in evaluation mode. One used weights initialised from the configuration and random seed. The other loaded the official pretrained weights locally. [Within-distance splits](../nk/split_landscapes.py) · [Feature extraction](embed.py) · [Official weights](https://huggingface.co/facebook/esm2_t6_8M_UR50D/blob/main/model.safetensors)

We stratified the training set by mutational distance into five folds shared across representations. Within each training fold, we removed constant features and fitted the scaler. We selected the ridge penalty by the lowest mean validation RMSE across folds, testing powers of ten from 10⁻⁶ to 10³. Each model was then refitted on the full training set, and its raw predictions were retained, including negative values. The training mean served as a constant baseline, for which Pearson and Spearman correlations are undefined. For each test distance, we resampled the same test variants in pairs across models 5,000 times and report the 2.5% and 97.5% quantiles of the RMSE difference. [Cross-validation folds](results/cv_folds.csv) · [Fold-level errors](results/cv_results.csv) · [Regression and independent verification](fit.py) · [Paired comparisons](compare_predictions.py)

**Reproduction.** Run the commands below from this directory with Python 3.12, PyTorch 2.9.1, Transformers 4.57.3, NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.7.2 and Matplotlib 3.11.2. The final command verifies the archived predictions. For an independent run, point all commands to the same new output directory. [Feature extraction settings and fingerprints](results/embedding_audit.json)

```sh
python prepare.py --out results --seed 42 --cap 2000
python embed.py --out results --seed 42 --batch-size 32
python fit.py --out results --seed 42
python plot.py --out results
python compare_predictions.py --out results --seed 42
python fit.py --out results --verify-only
```

## Results

| Representation or baseline | Single (16) | Double (419) | Triple (2,000) | Quadruple (2,000) |
|---|---:|---:|---:|---:|
| Training mean | 1.201 | 0.547 | 0.597 | **0.447** |
| One-hot encoding | 0.849 | 0.447 | **0.593** | 0.581 |
| Random ESM-2 | 0.853 | 0.454 | 0.650 | 0.877 |
| Pretrained ESM-2 | **0.442** | **0.382** | 0.690 | 0.958 |

The table gives test RMSE, with sample counts in parentheses. The training set contained 60 single and 1,672 double mutants, with mean fitness 0.312. The selected ridge penalties were 100 for one-hot encoding, 0.001 for random ESM-2 and 1 for pretrained ESM-2. The RMSE difference between pretrained and random ESM-2 was −0.072 for double mutants (paired 95% interval −0.121 to −0.024). It rose to +0.039 for triple mutants (+0.011 to +0.067) and +0.081 for quadruple mutants (+0.037 to +0.126). The difference between pretrained ESM-2 and one-hot encoding also changed from negative to positive. [All four metrics](results/metrics.csv) · [Paired differences and intervals](results/paired_rmse.csv) · [Test fitness distributions](results/test_fitness.csv) · [Selected penalties](results/best_parameters.csv)

![Figure 1. Empirical cumulative distribution of measured fitness by distance from the wild type](results/figures/fitness_by_distance.png)

**Figure 1. Low fitness becomes more common with distance.** Each curve includes all measured variants at that distance. The wild-type distribution jumps at 1. Median fitness fell about sixfold from double to quadruple mutants. In the sampled quadruple-mutant test set, 21.15% of labels were zero and 75% were at or below 0.0077. [SVG](results/figures/fitness_by_distance.svg)

![Figure 2. Four prediction metrics across mutational distances](results/figures/performance_by_distance.png)

**Figure 2. Model rankings depend on the metric.** Pearson correlation declined with each increase in distance for all three representations. Pretrained ESM-2 retained the highest Pearson *r* on triple mutants (0.447, compared with 0.435 for random ESM-2 and 0.416 for one-hot encoding), yet both controls had higher Spearman *ρ* and lower values on both error metrics. One-hot encoding had the highest Spearman *ρ* at all four distances. For quadruple mutants, the training-mean baseline had lower RMSE and mean absolute error (MAE) than all three models. [SVG](results/figures/performance_by_distance.svg)

![Figure 3. Measured versus predicted fitness by model and mutational distance](results/figures/observed_predicted_fitness.png)

**Figure 3. Pretrained ESM-2 systematically underestimated quadruple-mutant fitness.** Mean measured fitness in the quadruple-mutant test set was 0.056. Mean predicted fitness was −0.547, and 77.35% of predictions fell below zero. The scatterplots and error metrics retain these raw ridge predictions and show the shift in absolute scale. [SVG](results/figures/observed_predicted_fitness.svg) · [Individual predictions](results/predictions.csv)

![Figure 4. Cosine distance from the wild-type embedding at each mutational distance](results/figures/embedding_distance.png)

**Figure 4. Pretraining changed the distance to the wild-type embedding.** Across 6,167 sampled non-wild-type sequences, Spearman *ρ* between Hamming distance and cosine distance to the wild type was 0.775 for random ESM-2 and 0.655 for pretrained ESM-2. For quadruple mutants, median cosine distance fell from 0.01587 to 0.00771 with pretraining. Both encoders retained a positive association between mutation count and embedding distance. [SVG](results/figures/embedding_distance.svg) · [Quantiles by distance](results/geometry.csv)

## Findings and Limitations

Pretraining reduced absolute error on held-out single and double mutants relative to both random initialisation and one-hot encoding. That advantage disappeared at the two greater distances. Pretrained ESM-2 still had the highest Pearson correlation on triple mutants, while assigning negative fitness to many quadruple mutants with measured fitness near zero. Ranking variants and predicting fitness on the assay scale thus gave different accounts of extrapolation.

### Scope of interpretation

The comparison used one data split, one random encoder seed, whole-sequence mean pooling and a linear readout. The single-mutant test set contained 16 variants whose labels came from a separately calibrated, high-coverage assay. The paired intervals describe variation from sampling test variants with the fitted models held fixed. Embedding distance alone cannot resolve the separate contributions of binding and folding to the selection readout. [Original measurements and calibration](../../raw_data/GB1/README.md)
