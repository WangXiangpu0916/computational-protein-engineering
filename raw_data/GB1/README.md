# GB1 four-site experimental landscape

| File | Source | SHA-256 |
| --- | --- | --- |
| `gb1.csv` | [Sandhu et al. benchmark input at commit 5a292d0](https://raw.githubusercontent.com/RSCJacksonLab/nk-ml/5a292d05dd18af21caf2f2d5a9ec61632ba167e8/data/experimental_datasets/gb1.csv) | `8c0b9311cb6e0bedad65a180e13b390609067364dc57086ad863b8aef43293ec` |
| `elife-16965-supp1-v4.xlsx` | [Wu et al., original measured table](https://cdn.elifesciences.org/articles/16965/elife-16965-supp1-v4.xlsx) | `ac9a16295cd24110ad3ef4bcc57741f023ff9f3f5c3d9f5fdc0a94b996dca9b7` |

`reference.fasta` records the 56-residue GB1 assay domain. Wu et al. used the Olson et al. template. Its second residue is Q. The numbered positions 39, 40, 41 and 54 have reference identities V, D, G and V. The full-domain inputs use residues 1–56 and exclude the display linker and tag. [Wu et al., Figure 1 supplement 1B](https://doi.org/10.7554/eLife.16965.004) · [Olson et al., sequence axis in Figure 7B](https://escholarship.org/content/qt984667bg/qt984667bg.pdf#page=24)

The target is the published fitness score for the in vitro IgG-Fc binding selection. It reflects binding and the fraction of folded protein. Wu et al. calculated enrichment from the ratio of selected to input counts and normalized to the wild-type ratio (WT = 1). For single mutants, they used higher-coverage measurements from Olson et al., scaled by 1.159. They excluded variants with fewer than ten input reads. Study-specific detection limits affect interpretation of very small scores. [Wu et al., Results and Calculation of fitness](https://doi.org/10.7554/eLife.16965)

The task uses the `fitness` column from Sandhu et al.'s released CSV on its original linear scale. Sandhu et al. print a log formulation in Methods Eq. 2. The released CSV agrees instead with the published experimental fitness column from Wu et al. Cross-checking the two supplied files by four-letter variant ID matched all 149,361 rows and all reported Hamming distances. The largest absolute fitness difference was 1.78 × 10⁻¹⁵. Eight single mutants with zero selected reads in the Wu table have positive published fitness, consistent with the separate single-mutant calibration. [Sandhu et al., Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/) · [Wu et al., Supplementary file 1](https://doi.org/10.7554/eLife.16965.024)

The CSV contains 29,477 measured records with an explicit zero score and has no empty fitness fields. The 10,639 four-site genotypes absent from the measured table have unknown experimental fitness. Wu et al. supply regression imputations for these genotypes in Supplementary file 2. The experiment uses only the measured table. [Wu et al., Supplementary files](https://elifesciences.org/articles/16965/figures#additional-files)
