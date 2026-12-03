# Masked language modelling of the cutinase family

## Research Background

Can cutinase sequences help predict a missing residue beyond what amino acid frequencies alone would suggest? We trained a masked language model from random initial weights and evaluated residue recovery on held-out groups of similar proteins. We then used the same encoder before and after training to compare the representations of experimental constructs and their ability to predict PET hydrolysis activity. [Downstream activity prediction and pooling study](pet_activity/README.md)

## Methods

We removed gaps from 397 extant sequences and excluded two exact full-length matches to the experimental FASTA and nine more that matched apart from an extra initial methionine in the construct. The resulting corpus contained 386 sequences and 111,604 residue positions. We calculated pairwise identity over alignment columns where both sequences had a standard amino acid, linked pairs with ≥80% identity and assigned whole connected components to training or validation. The training set contained 347 sequences in 112 groups and the validation set 39 sequences in 23 groups. Maximum identity across the split was 79.46%. [Source alignment](../raw_data/cutinase/extant_alignment.fasta) · [Training corpus](pretraining_sequences.fasta) · [Corpus statistics](corpus_stats.json) · [Groups and split assignments](results/split.csv)

The bidirectional Transformer had two layers, four attention heads, a hidden width of 256 and 1,722,644 parameters. Each epoch, standard residues were independently selected with 15% probability. Of the selected positions, 80% received a mask, 10% a random residue and 10% retained their original residue, in expectation. We trained with AdamW and CUDA FP16 mixed precision, selecting weights by pooled cross-entropy across three fixed validation masks. We also evaluated the 4,021 targets actually presented as MASK and resampled whole similarity groups to estimate uncertainty. For each sequence, we averaged the final-layer states of its residues to obtain an embedding. [Training configuration](results/config.json) · [Fixed validation masks](results/validation_masks.npz) · [Training residue frequencies](results/train_frequencies.json)

**Reproduction.** Run `python evaluate.py` from this directory to evaluate the archived weights. The analysis uses Python 3.12, NumPy, CUDA-enabled PyTorch 2.9.1 and Matplotlib. To train from scratch, start with an empty `results` directory in a separate working copy and run `python prepare.py`, `python train.py` and `python evaluate.py` in that order. Use `python train.py --resume` to resume training. [Corpus preparation](prepare.py) · [Model definition](model.py) · [Training](train.py) · [Evaluation](evaluate.py)

## Results

| Predictor | Cross-entropy, all targets (nats) | Cross-entropy, MASK only (nats) | Accuracy, MASK only | Perplexity, MASK only |
| --- | ---: | ---: | ---: | ---: |
| Uniform distribution | 2.996 | 2.996 | 5.00% | 20.00 |
| Training residue frequencies | 2.822 | 2.811 | 10.94% | 16.62 |
| Randomly initialised encoder | 3.187 | 3.195 | 1.69% | 24.41 |
| Encoder with lowest validation loss | 2.164 | 2.282 | 32.31% | 9.80 |

Validation loss reached its minimum at epoch 131, and early stopping ended training at epoch 146. On positions presented as MASK, the trained model reduced cross-entropy by an average of 0.528 nats relative to the training-frequency baseline. The 95% percentile interval across 5,000 group-level resamples was 0.263–0.871 nats. [Full evaluation](results/validation_comparison.csv) · [Group-level resampling](results/masked_gain.json) · [Training history](results/history.csv) · [Learning curve](results/learning_curve.png)

Among the 18,721 pairs of 194 unique experimental sequences, median cosine distance increased from 0.0056 before training to 0.1136 after training. Pearson correlation between sequence distance and embedding distance fell from 0.884 to 0.528. Both 196 × 256 embedding matrices follow the experimental FASTA record order. Duplicate sequences retain a row for each sample. [Trained embeddings](results/embeddings_trained.npy) · [Random embeddings](results/embeddings_random.npy) · [Embedding geometry](results/embedding_analysis.csv) · [Distance plot](results/embedding_distances.png) · [Sample mapping](results/embedding_samples.csv) · [Initial weights](results/initial.pt) · [Selected weights](results/best.pt) · [Checkpoint for resuming training](results/checkpoint.pt)

## Findings and Limitations

The trained model recovered masked residues more accurately than a predictor using family-wide residue frequencies. Training also changed the relative distances between experimental sequences in embedding space.

### Scope of interpretation

The comparison does not distinguish the contributions of positional conservation, local sequence patterns and long-range interactions. The same validation set served for early stopping and scoring, and the resampling interval reflects variation among those validation groups. Sequence pairs can share a protein, so distance correlations are descriptive. The downstream study evaluates hydrolysis prediction by holding out complete sequences.
