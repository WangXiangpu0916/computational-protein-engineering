# Sequence representations and PET hydrolysis activity

## Background

Do nearby sequences in a protein representation have similar PET hydrolysis activities? Does retaining homologous residue positions improve activity prediction? We first compared distances in frozen representations with differences in measured activity. We then tested how well different ways of reading out those representations predicted activity for held-out sequences. The study compared the same family encoder before and after training, alongside pretrained LASE and ESM-2. [Extant MLM](../extant_mlm/README.md) · [Experimental cutinase data](https://doi.org/10.1126/sciadv.ads8318)

The original LASE study by Matthews, Spence and colleagues reported higher PETase prediction performance for LASE than for one-hot encoding with random forests. Here, aligned one-hot encoding had the lowest Ridge prediction error among the five primary representations. We tested whether changing the downstream regressor could recover the published ordering on the existing experimental records. [LASE paper](https://doi.org/10.1038/s42256-024-00935-2) · [Authors’ manuscript, Table 1](https://openresearch-repository.anu.edu.au/server/api/core/bitstreams/4019b540-97df-44a6-85b9-fc5c4ad027e1/content#page=12)

## Methods

The follow-up study compares phylogenetic contrastive learning, activity supervision and joint activity–MLM training on these folds, then tests a smaller label budget and homology-group holdouts. [Training-objective comparison](objectives/README.md)

**Samples and measurements.** We matched the experimental FASTA, the 267-column alignment and the published activity table by sample name, then checked each ungapped sequence. We excluded the `55_547` parent record with conflicting sequences and retained the double mutant that matched the assayed sequence. The analysis comprised 195 records and 194 unique sequences. Two TfCut2 records with identical sequences retained their separate measurements and always shared a fold. The target was control-subtracted, scaled A₂₆₀, including 13 negative values. [Analysis dataset](results/analysis_dataset.csv) · [Discrepancies and their resolution](results/anomalies.csv) · [Data quality checks](results/data_qc.json)

**Representations and distances.** In a common sample order, we generated alignment-based one-hot features (5,340 dimensions), official LASE embeddings (64), random and trained family-encoder embeddings (256 each) and ESM-2 650M embeddings (1,280). The family encoder and ESM-2 averaged final-layer states over residues. The 650M model used the GB1 study's batch encoding function with its own weights and the cutinase sequences. For LASE, we compared official pooling with pooling that excludes special tokens. We calculated Euclidean distances in the original feature space. Each record's five nearest neighbours came from other sequence groups. Ties at the fifth position shared the remaining weight equally. PCA and t-SNE were used for visualisation. [Shared ESM-2 pooling code](../../fitness_landscapes/gb1/embed.py) · [Feature matrices and sample order](results/representation_space/) · [Weight and embedding file inventory](results/embedding_sources.csv) · [Pooling verification](results/lase_verification.json)

**Held-out prediction.** We grouped records by full sequence and repeated five-fold outer cross-validation ten times. Within each outer training set, we selected the ridge penalty α by mean validation RMSE across four grouped inner folds, searching from 10⁻⁴ to 10⁴. Scalers were fitted on the corresponding training fold. The main analysis standardised each feature separately. A sensitivity analysis centred the features and used a single global scale. For each repeat, we combined the predictions from all five outer folds before computing metrics over the 195 records. We calculated paired differences between models within the same repeat. [Outer folds](results/functional_prediction/outer_splits.csv) · [Inner folds](results/functional_prediction/inner_splits.csv) · [Model settings](results/functional_prediction/settings.json)

**Pooling and residue position.** We placed the frozen encoder's 256-dimensional residue states into 267 homologous alignment columns. We compared whole-protein means, flattened position-specific states, position-specific differences from a reference, averages of difference vectors and a control that shuffled positions within each sequence. The full collection used `35_442` as its common reference. We fitted separate models to 105 variants whose parent and substitution list could both be verified from sequence. Of these, 40 derived from `35_442` and 65 from `55_547`. The subset retained the original fold assignments. We also tested the effect of raising the upper bound on α to 10⁷. [Sample annotation checks](results/pooling_ablation/mutation_audit.csv) · [Residue states](results/pooling_ablation/residue_states.npz) · [Fold sizes](results/pooling_ablation/split_sizes.csv)

**Downstream regressor comparison.** Both regressors received identical feature matrices and training-fold standardisation. The five primary inputs were aligned OHE, the random and extant-only family encoders, official LASE and ESM-2 650M. Two additional cached inputs tested alternative readouts of the same weights using residue-only LASE and the 68,352-dimensional aligned extant MLM. The budget-matched MLM and phylogenetic training arms archived weights and predictions, but generated feature matrices during evaluation. The supervised arms trained their encoders within folds. These arms lack directly reusable feature matrices for this comparison. [Frozen encoder evaluation](objectives/frozen.py) · [Training objectives](objectives/README.md)

We matched cached sample IDs and their row order to the activity table and matched each archived Ridge prediction to its sample name, activity, sequence group and saved outer fold. Both methods used the same 50 outer splits. We reused the standard-scaled Ridge predictions from the original nine-penalty search, including the original grid for aligned MLM. For the forest, we fixed one point in the official search space before fitting. It used 300 bootstrap trees, squared-error splits, depth at most 10, and the square root of the feature count at each split. The minimum split and leaf fractions were 0.01 and 0.005 (two training records and one record, respectively, at these fold sizes). Every representation shared the seed for a given fold, specified as 5200 + 5 × (repeat − 1) + fold with one-based indices. The forest used no hyperparameter search or activity-guided feature selection. [Official RF parameter space](https://github.com/RSCJacksonLab/local-ancestral-sequence-embeddings/blob/main/sklearn_regressors/sklearn_regressor_optimization.py) · [Comparison script](compare_regressors.py) · [Run settings](results/regressor_comparison/settings.json)

For each complete set of 195 out-of-fold predictions we calculated Pearson correlation, squared Pearson correlation, Spearman rank correlation, RMSE, MAE and the coefficient of determination. Pearson *r*² squares the correlation within each repeat. The coefficient of determination, R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², also captures prediction bias and scale error. Each forest-minus-Ridge contrast paired metrics from the same repeat. We report the ten observations, their mean, sample standard deviation, median and quartiles. RMSE and MAE are in scaled A₂₆₀ units.

### Reproduction

Run the two commands below from this directory to reproduce the regressor comparison using the archived matrices, folds and Ridge predictions.

```sh
python compare_regressors.py
python plot_regressor_comparison.py
```

Run the commands below from this directory. The [sequence group registry](sequence_groups.csv) fixes the group order for cross-validation and the per-sequence seeds for the site-shuffle control. With archived representations, predictions or residue matrices, start at the corresponding downstream step. Full feature extraction requires the authors' LASE source ZIP at commit `298c67c8ea5153010265893aa9a72f1682f013f5` and a local ESM-2 650M model directory at revision `08e4846e537177426273712802403f7ba8261b6c`. Set `LASE_ARCHIVE` and `ESM2_DIR` to their respective paths. The model directory must contain the weights, configuration, vocabulary and tokenizer configuration. [LASE source ZIP](https://codeload.github.com/RSCJacksonLab/cutinase_lase/zip/298c67c8ea5153010265893aa9a72f1682f013f5) · [ESM-2 model files](https://huggingface.co/biohub/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) · [Inference dependencies and versions](results/lase_verification.json) · [Numerical analysis environment](results/functional_prediction/settings.json)

```powershell
python quality_control.py
python map_embeddings.py
python lase_pooling.py $env:LASE_ARCHIVE
python extract_representations.py $env:LASE_ARCHIVE --esm-dir $env:ESM2_DIR
python analyze_representation_space.py
python plot_representation_space.py

python prediction_splits.py
python fit_functional_prediction.py
python summarize_functional_prediction.py
python plot_functional_prediction.py

python pooling_features.py
python pooling_prediction.py
python pooling_prediction.py --extended-alpha
python plot_pooling_ablation.py
```

Run `python fit_functional_prediction.py --verify-only` to recompute the ridge fits independently from the saved features and splits. The archived check covered 21,600 candidate errors across inner folds and 600 outer models. Every selected α matched, and the maximum absolute difference in outer-fold predictions was 3.32 × 10⁻¹². [Independent numerical verification](results/functional_prediction/verification.json)

## Results

### Downstream regressor comparison

Switching to a random forest increased Pearson *r* and decreased RMSE in all ten repeats for each of the four primary PLM representations. Aligned OHE moved in the opposite direction in all ten. Official LASE had the largest mean improvement in both metrics, but remained fifth among the five primary inputs on both. The table gives repeat means. Δ is the within-repeat forest score minus its paired Ridge score. [Record-level paired predictions](results/regressor_comparison/oof_predictions.csv) · [Six metrics by repeat](results/regressor_comparison/metrics_by_repeat.csv) · [Means, SDs, medians and quartiles](results/regressor_comparison/performance_summary.csv)

| Representation | Ridge *r* | Forest *r* | Δ*r* | Ridge RMSE | Forest RMSE | ΔRMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned OHE | 0.7190 | 0.6841 | −0.0349 | 0.2029 | 0.2148 | +0.0119 |
| Random PLM | 0.5677 | 0.6577 | +0.0900 | 0.2419 | 0.2205 | −0.0214 |
| Extant-only MLM | 0.5053 | 0.6389 | +0.1336 | 0.2531 | 0.2250 | −0.0281 |
| Pretrained LASE | 0.4483 | 0.6227 | +0.1743 | 0.2633 | 0.2293 | −0.0340 |
| ESM-2 650M | 0.5804 | 0.6833 | +0.1029 | 0.2408 | 0.2138 | −0.0270 |
| LASE, residues only (control) | 0.4515 | 0.6243 | +0.1728 | 0.2628 | 0.2290 | −0.0338 |
| Extant MLM, aligned (control) | 0.6794 | 0.6801 | +0.0007 | 0.2145 | 0.2147 | +0.0002 |

![Ten repeat scores per regressor and representation, with medians and interquartile ranges](figures/regressor_performance.png)

**Figure 1. Functional prediction performance across representations and regression models.** Each dot represents one complete set of 195 held-out predictions. For each representation, the upper and lower rows show Ridge and forest results, respectively. RMSE is in scaled A₂₆₀ units. [300 dpi PNG](figures/regressor_performance.png) · [SVG](figures/regressor_performance.svg)

Among the five primary inputs, ESM-2 and OHE exchanged first and second place by mean RMSE. ESM-2 beat OHE in seven forest repeats, with a mean RMSE difference of −0.0010 and a range of −0.0077 to +0.0084. Their Pearson correlations split five repeats apiece, with OHE narrowly ahead on the mean. OHE also retained a larger advantage in Spearman ρ (0.7554 versus 0.6858). Official LASE beat OHE in zero forest repeats on either Pearson *r* or RMSE. The residue-only LASE control gave similar results, while the aligned MLM control showed little mean RMSE change. Across both regressors, Ridge on aligned OHE retained the lowest mean RMSE. [Paired changes by repeat](results/regressor_comparison/paired_by_repeat.csv) · [Paired distributions](results/regressor_comparison/paired_summary.csv)

![Paired forest-minus-Ridge changes in Pearson correlation and RMSE, with ranks of the five primary inputs](figures/regressor_paired_changes.png)

**Figure 2. Effect of downstream regression model on predictive performance.** Positive Δ*r* and negative ΔRMSE favour the forest. The rank column orders the five primary inputs by their mean RMSE under each regressor. [300 dpi PNG](figures/regressor_paired_changes.png) · [SVG](figures/regressor_paired_changes.svg)

### Representation geometry and Ridge readouts

**Embedding distance and activity difference.** Across the five representations, the mean absolute difference in activity between a record and its five nearest neighbours ranged from 0.174 to 0.189, below the mean of 0.297 over all pairs with different sequences. Across all 18,915 record pairs, Spearman *ρ* between feature distance and absolute activity difference ranged from −0.063 to −0.013. After family-encoder training, the fraction of neighbours from the same experimental phase rose from 79.1% to 87.0%, while mean neighbour activity difference fell from 0.1889 to 0.1872. Removing special tokens from LASE pooling changed the vectors for 192 records. Pairwise distance rankings remained closely aligned across the two pooling methods (ρ = 0.999925). [Neighbour statistics](results/representation_space/space_metrics.csv) · [Distance and activity differences](results/representation_space/distance_activity.csv) · [LASE pooling sensitivity](results/representation_space/lase_sensitivity.json) · [Sequence-space plot](figures/tsne_activity.png)

**Activity of held-out sequences.** The table reports means across ten complete sets of held-out predictions. Positional one-hot encoding gave the lowest RMSE in every repeat. With global scaling, its mean RMSE was 0.2041. Recombinants were harder to predict. Mean one-hot MAE was 0.2852 for 40 recombinants and 0.0762 for 47 ancestral reconstruction records. [Individual held-out predictions](results/functional_prediction/oof_predictions.csv) · [Paired comparisons](results/functional_prediction/paired_summary.csv) · [Errors by experimental phase](results/functional_prediction/phase_error_summary.csv)

| Model or baseline | RMSE | MAE | Spearman ρ |
| --- | ---: | ---: | ---: |
| Fold training mean | 0.2936 | 0.2205 | −0.1331 |
| Positional one-hot encoding | 0.2029 | 0.1394 | 0.7809 |
| Official LASE | 0.2633 | 0.1902 | 0.5739 |
| Random family encoder | 0.2419 | 0.1806 | 0.6805 |
| Trained family encoder | 0.2531 | 0.1878 | 0.6399 |
| ESM-2 650M | 0.2408 | 0.1695 | 0.6838 |

The training-mean baseline is constant within each outer fold. Its rank correlation arises from differences among fold means when predictions are combined within a repeat. [All metrics and variation across splits](results/functional_prediction/performance_summary.csv)

**Effect of retaining homologous positions.** Across the full collection, flattening the trained encoder's states by position gave an RMSE of 0.2145, compared with 0.2531 for whole-protein mean pooling and 0.2621 after shuffling positions at the same dimensionality. On the 105 variants with verified parents, the original α grid gave RMSEs of 0.2701 for whole-protein means, 0.2772 for flattened states and 0.2995 for mean difference vectors restricted to verified substitution sites. Extending the regularisation range reduced RMSE for flattened states to 0.2685. The substitution-site mean remained at 0.2995. [Main pooling comparison](results/pooling_ablation/performance_summary.csv) · [Extended α range](results/pooling_ablation/alpha_sensitivity/performance_summary.csv) · [Results by parent](results/pooling_ablation/by_parent_summary.csv)

![Held-out errors and rank correlations for different pooling methods in the full collection and the subset with verified parents](figures/pooling_performance.png)

## Discussion and Limitations

The forest narrowed the mean RMSE gap between official LASE and OHE from 0.0604 to 0.0145. Regressor choice therefore helps explain the size of the discrepancy with the published LASE benchmark. It did not reproduce the published LASE–OHE ordering. The ordering for ESM-2 depended on the metric. Its forest achieved a slightly lower mean RMSE than the OHE forest, while OHE retained higher mean Pearson and Spearman correlations. The advantage of aligned OHE with Ridge also shows that a forest need not be the best downstream choice for every representation.

The authors’ manuscript describes 196 PETase variants and averages scores over five random 20% holdouts. Here, the audited cohort contains 195 records, identical sequences share a fold, and each repeat pools predictions for all 195 records before scoring. The original study also selected LASE checkpoints, min–max scaled labels and tuned forests by three-fold Bayesian search. We used the archived cutinase weights and activity scale, a single prespecified forest configuration and the archived, inner-tuned Ridge predictions. These choices limit conclusions about optimal forests and the source of the published ranking. The manuscript uses the term Pearson R², while the official holdout routine calls scikit-learn’s `r2_score`. Our separate columns permit either comparison without assuming the two measures coincide. For the ESM-2 forest, mean squared Pearson correlation was 0.4674 and mean coefficient of determination was 0.4624. [Authors’ methods and PETase results](https://openresearch-repository.anu.edu.au/server/api/core/bitstreams/4019b540-97df-44a6-85b9-fc5c4ad027e1/content) · [Official tuning and scoring code](https://github.com/RSCJacksonLab/local-ancestral-sequence-embeddings/blob/main/sklearn_regressors/SklearnRegressorOptimization.py)

After training, the family encoder more often placed sequences from the same experimental phase near one another, yet its activity prediction error increased relative to the random encoder. In the full collection, shuffling positions increased error, supporting a contribution from homologous position to the linear readout. In the subset with verified parents, the benefit of retaining positions depended on regularisation strength. Restricting the readout to verified substitution sites did not improve accuracy.

### Scope of interpretation

Grouping identical sequences prevents duplicate inputs from crossing folds. Closely related constructs can still occur in different folds. The ten repeats reuse the same measurements and quantify sensitivity to the split. Pairwise distance correlations are descriptive because pairs can share a sequence. The two pooling experiments differ in sample size, sequence background and training distribution, so the comparison cannot isolate the causal effect of an individual mutation. The label “Task 8” in archived figures refers to the family encoder trained in this repository.
