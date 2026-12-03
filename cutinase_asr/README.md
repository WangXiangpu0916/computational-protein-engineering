# Ancestral uncertainty in PET-hydrolysing cutinases

## Research Background

How does the choice of phylogenetic tree affect the inferred sequence of the most recent common ancestor of LCC and TfCut2? We compared ancestral residues and their posterior probabilities across three candidate trees, then related those inferences to published PET hydrolysis measurements for ancestral constructs and their single-residue variants. [Ancestral reconstructions and activity assays from Vongsouthi et al.](https://doi.org/10.1126/sciadv.ads8318) · [Published data revision](https://github.com/RSCJacksonLab/cutinase_lase/tree/298c67c8ea5153010265893aa9a72f1682f013f5/data)

## Methods

The inputs were a 753-column alignment of 397 extant cutinases and trees 10, 35 and 55 from the 100 published trees. For each tree, we verified the node corresponding to the most recent common ancestor of LCC and TfCut2 and identified its descendants. CodeML 4.9j used the published topology and branch lengths, the LG substitution matrix and four discrete gamma rate categories. We estimated the gamma shape parameter α separately for each tree and selected the amino acid with the highest marginal posterior probability in each column.

We inferred the presence of an ancestral residue separately by binary parsimony. We retained a column only when assigning a residue had a strictly lower parsimony cost than assigning a gap. [Source alignment and candidate trees](../raw_data/cutinase/) · [Trees and ancestral nodes](results/tree_mrca.csv) · [CodeML settings](codeml.ctl)

For the published parents, we used the sequences with an initial methionine from the activity CSV. The published FASTA entry named `55_547` represents a disulfide construct, whereas the CSV gives the parent with N206/S253. We compared each reconstruction with its published sequence by global BLOSUM62 alignment. To map columns across the two alignments, we used the votes of 11 extant constructs present in both and checked disputed mappings against all equally optimal global alignments. We normalised each tree's 20-state posterior distribution before calculating pairwise Jensen–Shannon divergence. For activity, we retained all three technical replicates per sample of the published control-subtracted, scaled A₂₆₀ measured after 16 h at 60 °C. [Published reference sequences](results/ancestor_references.fasta) · [Coordinate map](results/coordinate_map.csv) · [Parent activity measurements](results/parent_activity.csv)

**Reproduction.** Run the PowerShell commands below from this directory. The archived per-tree posteriors allow the analysis to start at `compare_ancestors.py`. Full reconstruction requires the CodeML executable from PAML 4.9j and the matching `dat/lg.dat`. The commands read both paths from environment variables and use a separate working directory for each tree. Downstream analyses use Biopython, NumPy, pandas and Matplotlib. [PAML 4.9j release](https://github.com/abacus-gene/paml/releases/download/releases-prior-to-v4.10/paml4.9j.tgz)

```powershell
foreach ($tree in 10, 35, 55) {
    python reconstruct.py "$env:TEMP/cutinase-asr/tree_$tree" $env:CODEML $env:PAML_LG --tree $tree
    if ($LASTEXITCODE) { throw "CodeML failed for tree $tree" }
}
python compare_ancestors.py
python map_assays.py
python plot_assays.py
```

## Results

| Tree | Ancestral node | Descendant tips | Fitted α | Log likelihood | Full-length identity to published reference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [10](results/tree_10/) | 543 | 97 | 0.76143 | −83564.119393 | 97.34% |
| [35](results/tree_35/) | 442 | 91 | 0.74436 | −83519.825209 | 95.44% |
| [55](results/tree_55/) | 547 | 97 | 0.73812 | −83555.844433 | 96.58% |

All three trees retained the same 260 columns. At column 288, the parsimony costs for presence and absence were equal. The reconstructions differed at 10 positions, with pairwise differences of 7, 7 and 6 residues. For each column, we took the lowest posterior probability assigned to a tree's top residue across the three trees. The median of this minimum was 0.564 at the 10 variable columns and 0.999 at the other 250. The global alignment of the tree 35 reconstruction to its published reference contained 251 matches across 263 columns, with 7 substitutions and 5 columns containing a gap in one sequence. [Full-length identities](results/published_comparisons.csv) · [Reconstructed sequences](results/ancestors_753.fasta) · [Pairwise differences](results/pairwise_distances.csv) · [Posterior support summary](results/confidence_summary.csv)

The three published ancestral sequences varied at 11 positions, of which 10 mapped to homologous columns in the reconstructions. Seven positions reproduced the residue pattern across the three published sequences. At two further positions, all trees favoured the same residue, but their maximum pairwise divergence exceeded the 95th percentile for columns with a shared residue (0.07604 bits). Published position 52 had two candidate mappings, columns 288 and 289, and was excluded from the mapped-site count. [Column-level posterior comparisons](results/homologous_sites.csv) · [Published substitutions and candidate columns](results/published_substitutions.csv)

![Substitutions in the published ancestors, reconstructed residues and posterior divergence across trees](figures/published_sites.png)

Of 29 single-substitution variants of `35_442`, 28 could be mapped. On tree 35, 7 of the mapped alternatives ranked first by posterior probability, 19 ranked second and 2 ranked third. Across all 29 constructs, 27 had lower mean measured activity than the parent. The median difference from the parent was −0.151. The descriptive Spearman correlation between the alternative's posterior probability and its activity difference from the parent was −0.304. Two second-ranked alternatives, S15A (posterior 0.432) and I225V (0.437), gave scaled A₂₆₀ values of 0.376 and 0.197, respectively. The parent mean was 0.369. [Tested alternatives, posteriors and measurements](results/tested_alternates.csv) · [Activity versus posterior support](figures/alternate_activity.png)

## Findings and Limitations

Positions at which the trees inferred different residues tended to have weaker support for the top residue on at least one tree. Alternatives with similar posterior support had different measured activities. The posterior quantifies support for a residue state conditional on the tree and substitution model.

### Scope of interpretation

The three trees share an alignment but differ in topology, branch lengths, fitted rate parameters and, in some cases, descendant membership. These factors vary together across the three reconstructions, so their individual contributions cannot be estimated here.

Full-length identity includes gap columns, and ancestral length depends on the residue-presence rule. A run of serines admits equally optimal alignments. Per-tree posterior tables use coordinates from the first optimum. Comparisons with the activity assay use coordinates anchored by extant proteins, which map published R114 to column 355 of the original alignment. Activity was measured for the published constructs. The three computational reconstructions have no direct activity measurements. The standard error across technical replicates describes measurement precision for a given construct.
