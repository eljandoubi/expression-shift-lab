# expression-shift-lab

When a model predicts a gene's expression from a person's genome, does it
predict the differences between people for the same gene, or mostly the
differences between genes?

Genes differ from each other far more than people differ for one gene. A model
that only gets each gene's average level right already scores well when genes
are scored together, and says almost nothing about people. This repository
measures both parts, for small models, on public RNA-seq from lymphoblastoid
cell lines of 1000 Genomes individuals (chromosome 22 only).

Mostly the differences between genes. In this data set 94.4% of the variance
lies between genes, and any model with one intercept per gene reproduces that
part almost perfectly whatever the genotype says. On the 5.6% that lies within
genes, ridge and elastic net explain 3.6% of the variance of individuals they
never saw. The mean per-gene correlation is 0.063, against -0.065 and -0.061
when the same models are fitted on shuffled genotypes. No gene reaches r = 0.2
after shuffling, and 67 and 72 of the 425 genes do on average with the real
genotypes. About a third of the genes pass a signal threshold set on the
shuffled runs, and the correlation is concentrated in them (mean r 0.241 and
0.255). A small MLP and a small sequence CNN do worse than the linear models on
squared error (tables below).

## Results

To read the tables:

- The gene-mean model has a negative pooled correlation. In each fold its
  prediction is the mean of the other folds, which is slightly low when the
  held-out fold is high, so the pooled r sits below zero by construction (mean
  over genes: -0.087). A model with no signal lands near that value, not near
  zero. Noisy predictions move it toward zero, so mean r is best read against
  the same model fitted on shuffled genotypes.
- Every per-gene model has its own intercept, so its across-gene r and its R2 on
  the between-gene part are close to 1 whatever the genotype says. Those two
  columns do not measure what the question asks.

### Held-out individuals, all genes

Scale: 425 genes, 445 individuals (358 European, 87 African), 3 seeds, 5 folds per seed, predictions pooled over the folds so each individual is predicted once.

| model | mean r over genes (95% CI over genes) | mean r, European rows only | genes with r >= 0.2 | same count, shuffled genotype | mean r, shuffled genotype | R2 against the gene-mean model |
|---|---|---|---|---|---|---|
| gene mean | -0.087 (-0.089 to -0.085) | -0.086 | 0 | 0 | -0.087 | 0.000 |
| ridge | 0.063 (0.047 to 0.081) | 0.062 | 66.7 (64 to 70) | 0 | -0.065 | 0.029 (0.021 to 0.037) |
| elastic net | 0.063 (0.047 to 0.081) | 0.062 | 72.3 (70 to 75) | 0 | -0.061 | 0.031 (0.023 to 0.040) |

Observed variance: 0.944 between genes and 0.056 within genes.

| model | R2 on the between-gene part | R2 on the within-gene part | mean per-gene R2, within | across-gene r of the gene means |
|---|---|---|---|---|
| gene mean | 1.000 (sd 0.000) | -0.004 (sd 0.000) | -0.005 | 1.000 (sd 0.000) |
| ridge | 1.000 (sd 0.000) | 0.036 (sd 0.001) | 0.024 | 1.000 (sd 0.000) |
| elastic net | 1.000 (sd 0.000) | 0.036 (sd 0.001) | 0.026 | 1.000 (sd 0.000) |

The first table scores the correlation between predicted and observed values
across individuals, one gene at a time. Ridge and elastic net both reach a mean
of 0.063, against -0.087 for the gene mean (the pooled-correlation effect
described above), and about 67 and 72 of the 425 genes have r at or above 0.2.
The two models differ by 0.0001 in mean r (paired bootstrap interval -0.004 to
0.004, `results/main.json`, key `paired_difference_in_r`), so they cannot be told
apart here. Keeping only the European rows moves the means by 0.001.

The second table answers the question. Between genes lies 94.4% of the
variance, and every model reproduces it (R2 1.000, across-gene r 1.000) because
each gene has its own intercept. Within genes lies the other 5.6%, where the
genotype could matter: ridge and elastic net explain 3.6% of it on held-out
individuals (mean per-gene R2 0.024 and 0.026), and the gene mean explains none
(-0.4%).

![Per-gene held-out correlation: elastic net, shuffled genotype, gene mean](results/per_gene_correlation.png)

![R2 on the between-gene and within-gene parts of the variance](results/variance_parts.png)

### Shuffled genotype control

| model | mean r | sd of r over genes | 95th percentile of r | genes at threshold |
|---|---|---|---|---|
| gene mean | -0.087 | 0.019 | -0.057 | 0 |
| ridge | -0.065 | 0.034 | -0.008 | 0 |
| elastic net | -0.061 | 0.033 | -0.002 | 0 |

With the genotype rows shuffled across individuals, no gene reaches r = 0.2 for
any model, and the 95th percentile of r is -0.008 for ridge and -0.002 for
elastic net. The mean r of the shuffled models (-0.065 and -0.061) sits between
the gene mean (-0.087) and zero: noise in the predictions shrinks the negative
effect of the training mean toward zero. The real models are at 0.063, so their
score and their genes above 0.2 do not come from the pipeline alone. Shuffled
models also get 1.000 on the between-gene part, and their within-gene R2 is
slightly negative (down to -0.012, `results/shuffled.json`, key
`r2_within_by_seed`).

### Genes with a plausible cis signal

Genes selected per seed: [145, 141, 142] of 425 (inner-CV R2 of the elastic net above 0.0141, the 95% point of the shuffled-genotype runs).

| model | mean r, selected genes | mean per-gene R2 within, selected genes | mean r, all genes | mean per-gene R2 within, all genes |
|---|---|---|---|---|
| gene mean | -0.086 (sd 0.002) | -0.005 (sd 0.000) | -0.087 | -0.005 |
| ridge | 0.241 (sd 0.003) | 0.081 (sd 0.001) | 0.063 | 0.024 |
| elastic net | 0.255 (sd 0.002) | 0.090 (sd 0.001) | 0.063 | 0.026 |

About a third of the genes (141 to 145 per seed) pass the selection. On them the
mean correlation is 0.241 for ridge and 0.255 for elastic net, and the mean
per-gene within-gene R2 is 0.081 and 0.090, against 0.063 and 0.024 to 0.026 over
all genes. The selection never sees held-out rows. When the threshold is set on
two seeds of the shuffled runs and applied to the shuffled genes of the third,
4.1% to 5.5% of them pass (`results/restricted.json`, key
`null_exceedance_leave_one_seed_out`).

### Training size

Genes: 425.

| training individuals | mean r, gene mean | mean r, ridge | mean r, elastic net | R2 against the gene mean, ridge | R2 against the gene mean, elastic net |
|---|---|---|---|---|---|
| 50 | -0.015 (-0.017 to -0.012) | 0.044 (0.034 to 0.055) | 0.039 (0.029 to 0.050) | -0.014 (-0.020 to -0.007) | -0.015 (-0.021 to -0.008) |
| 100 | -0.024 (-0.026 to -0.021) | 0.054 (0.042 to 0.067) | 0.049 (0.037 to 0.063) | 0.007 (0.001 to 0.014) | 0.008 (0.001 to 0.015) |
| 200 | -0.044 (-0.046 to -0.042) | 0.064 (0.051 to 0.079) | 0.061 (0.046 to 0.076) | 0.021 (0.014 to 0.029) | 0.023 (0.016 to 0.031) |
| all (356) | -0.087 (-0.089 to -0.085) | 0.063 (0.047 to 0.081) | 0.063 (0.047 to 0.081) | 0.029 (0.021 to 0.037) | 0.031 (0.023 to 0.040) |

Ridge and elastic net gain from more training individuals, and the curve has not
flattened. R2 against the gene mean is below zero with 50 training individuals
(-0.014 and -0.015), 0.007 and 0.008 with 100, 0.021 and 0.023 with 200, and 0.029
and 0.031 with all 356. The mean r columns mix that gain with a shift of the
baseline: the gene-mean model's own r goes from -0.015 with 50 individuals to
-0.087 with all of them, because a noisier training mean shrinks the negative
correlation toward zero. R2 against the gene mean is the fairer reading. Each row
trains on a random subset of the training folds and tests on the same folds.

![R2 against the gene-mean model by number of training individuals](results/sample_size.png)

### Ancestry shift

| model | mean r, held-out European (5-fold in European) | mean r, African (n = 87) | African genes at threshold | African genes with a constant prediction | African mean r, shuffled genotype | R2 within, European | R2 within, African | mean per-gene R2 within, European | mean per-gene R2 within, African |
|---|---|---|---|---|---|---|---|---|---|
| gene mean | -0.099 (-0.101 to -0.097) | 0.000 | 0 | 425 | -0.091 | -0.007 (sd 0.001) | 0.000 (sd 0.000) | -0.006 | 0.000 |
| ridge | 0.058 (0.042 to 0.078) | 0.053 (0.038 to 0.068) | 59.3 (59 to 60) | 0 | -0.067 | 0.031 (sd 0.003) | 0.024 (sd 0.001) | 0.023 | 0.005 |
| elastic net | 0.052 (0.035 to 0.071) | 0.054 (0.042 to 0.069) | 56.0 (54 to 59) | 164.0 (159 to 169) | -0.066 | 0.036 (sd 0.003) | 0.025 (sd 0.001) | 0.024 | 0.008 |

Trained on all 358 European individuals and applied to the 87 African
individuals, ridge reaches a mean r of 0.053 and elastic net 0.054, with about
59 and 56 of the 425 genes at or above 0.2. The elastic net keeps no SNP for
about 164 genes, so it predicts one value for every African individual there
and those genes count as r = 0. Inside the European individuals (5-fold CV,
each fit trains on four fifths of them) the means are 0.058 and 0.052, so the
correlation holds up on African individuals. The no-signal reference in that
column comes from the shuffled run restricted to the same 87 individuals (-0.067
and -0.066). The gene-mean model predicts one constant for every African
individual, so all 425 genes count as r = 0 for it.

The within-gene R2 is lower for African individuals (0.024 and 0.025, against
0.031 and 0.036 inside European individuals) and the mean per-gene R2 drops more
(0.005 and 0.008, against 0.023 and 0.024). R2 depends on the scale of the
predictions and r does not, so the pattern fits predicted effects that are less
accurate or on the wrong scale in African individuals. This study does not test
which. The African group is one population (YRI), so this is one shift and not a
general result about ancestry.

### Small MLP

Genes: 107 of 425 (a regular subset).

| model | mean r (95% CI over genes) | genes with r >= 0.2 | mean per-gene R2, within | R2 against the gene-mean model |
|---|---|---|---|---|
| gene mean | -0.089 (-0.093 to -0.085) | 0 | -0.005 | 0.000 |
| ridge | 0.042 (0.009 to 0.075) | 14.7 (14 to 15) | 0.022 | 0.027 (0.012 to 0.043) |
| elastic net | 0.042 (0.010 to 0.077) | 15.7 (14 to 17) | 0.022 | 0.027 (0.013 to 0.045) |
| MLP | 0.061 (0.036 to 0.088) | 12 | -0.108 | -0.104 (-0.126 to -0.081) |
| ridge, shuffled genotype | -0.067 (-0.074 to -0.059) | 0 | -0.008 | -0.003 (-0.004 to -0.002) |
| elastic net, shuffled genotype | -0.062 (-0.069 to -0.055) | 0 | -0.008 | -0.003 (-0.004 to -0.002) |
| MLP, shuffled genotype | -0.005 (-0.012 to 0.001) | 0 | -0.151 | -0.146 (-0.159 to -0.135) |

On these 107 genes the MLP has a mean r of 0.061, above ridge and elastic net
(0.042), but the intervals overlap and fewer of its genes reach r = 0.2 (12
against about 15). Its squared error is above the gene mean's (R2 against the
gene mean -0.104, mean per-gene within-gene R2 -0.108): its predictions vary more
than the signal they carry. With shuffled genotypes it fits noise just as
freely (R2 against the gene mean -0.146). Noisy predictions pull the negative
correlation of the training mean toward zero, so its shuffled mean r (-0.005)
sits above that of the shuffled linear models (-0.067 and -0.062). Read against
its own shuffled value, the MLP goes from -0.005 to 0.061, ridge from -0.067 to
0.042 and elastic net from -0.062 to 0.042. The MLP does not beat the linear
models here. Weight decay was limited to 0.1 or 1 and epochs to 100, and a
wider search could change that.

### Sequence CNN

17745 parameters, 1024 bp window, 800 steps of 128 cells. One held-out fold per seed (seeds 0, 1, 2; 89 individuals each); every model is scored on the same rows.

| model | mean r over genes | genes at threshold | genes with a constant prediction | R2 on the between-gene part | R2 on the within-gene part | mean per-gene R2, within | across-gene r of the gene means |
|---|---|---|---|---|---|---|---|
| gene mean | 0.000 (sd 0.000) | 0 | 425 | 0.999 (sd 0.000) | 0.000 (sd 0.000) | 0.000 (sd 0.000) | 1.000 (sd 0.000) |
| ridge | 0.115 (sd 0.004) | 112.7 (102 to 121) | 0 | 0.999 (sd 0.000) | 0.041 (sd 0.002) | 0.027 (sd 0.003) | 1.000 (sd 0.000) |
| elastic net | 0.105 (sd 0.006) | 101.7 (88 to 109) | 160.7 (157 to 164) | 0.999 (sd 0.000) | 0.041 (sd 0.006) | 0.030 (sd 0.003) | 1.000 (sd 0.000) |
| sequence CNN | 0.009 (sd 0.008) | 32.7 (25 to 40) | 21.7 (11 to 42) | 0.905 (sd 0.012) | -0.007 (sd 0.003) | -0.121 (sd 0.084) | 0.952 (sd 0.004) |
| sequence CNN, shuffled genotype | 0.004 (sd 0.003) | 12.7 (7 to 18) | 10.7 (10 to 11) | 0.904 (sd 0.012) | -0.007 (sd 0.001) | -0.177 (sd 0.075) | 0.954 (sd 0.001) |

The CNN is scored on one held-out fold per seed (89 individuals), and every model
in this table is scored on the same rows. A single fold has no pooled-correlation
effect, so these r values are higher than the pooled ones above. The gene-mean
model predicts a constant there, so all 425 genes count as r = 0 for it. Ridge
reaches a mean r of 0.115 and elastic net 0.105 on these rows. The elastic net
keeps no SNP for about 161 genes, which count as r = 0. The network reaches 0.009
(it returns one value for every individual in about 22 genes) and 0.004 on
shuffled genotypes. It has more genes at r = 0.2 than its shuffled control (32.7
against 12.7 on average, with ranges that do not overlap), which suggests some
genotype signal in a few genes, but ridge and elastic net have about 113 and
102.

Its R2 on the within-gene part is -0.007, the same as its shuffled control and
below the 0.041 of the linear models. It has no per-gene intercept and gets 0.905
of the between-gene part (0.999 for the linear models): it learns gene means from
the sequence window (across-gene r 0.952), but only for genes it has seen in
training. The 800 steps of 128 cells are less than one pass over the training
cells, so the network is undertrained, and a longer run could change these
numbers.

## What is in the repo

- `src/expression_shift/`: readers, the models, the cross-validation runner, the
  scores, and the code that prints the tables and draws the figures.
- `scripts/`: one script per step of the commands below.
- `results/`: the JSON and CSV files that every table and figure is built from,
  and the figures. A test checks that each table in this README is the one
  `scripts/report.py` prints from these files.
- `tests/`: unit tests on tiny synthetic arrays.

## Reproduce

Python 3.11 or newer and scikit-learn 1.7 or newer are needed.

```
python -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/prepare_data.py
for run in main shuffled ancestry sample-size; do
  python scripts/run_experiments.py $run --data data/processed --work data/work \
    --workers 4
done
for run in mlp mlp-shuffled; do
  python scripts/run_experiments.py $run --data data/processed --work data/work \
    --workers 4 --gene-stride 4
done
python scripts/run_cnn.py --data data/processed --work data/work --steps 800
python scripts/run_cnn.py --data data/processed --work data/work --steps 800 --shuffle
python scripts/summarize_results.py --data data/processed --work data/work \
  --out results
python scripts/report.py
python scripts/make_figures.py
pytest -q
```

`download_data.py` checks the size and md5 of every file against the values in
`src/expression_shift/download.py`. The tests use tiny synthetic arrays and
download nothing.

## Method notes

### Data

All files are public.

- Expression: GEUVADIS (E-GEUV-1) RPKM of 462 lymphoblastoid cell lines,
  `GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz`. Genes with zero counts in
  more than half of the samples are removed and technical variation is removed
  with PEER (10 factors). The file has 633 gene rows on chromosome 22.
- Genotypes: 1000 Genomes phase 3, chromosome 22, phased, hg19. Only biallelic
  SNPs are used.
- Sample panel: the phase 3 panel gives the super population of each sample.
  445 of the 462 expression samples are in it: 358 European and 87 African
  (Yoruba). The other 17 are dropped.
- Sequence: UCSC hg19 `chr22.fa.gz` and the `refGene` transcript starts. A gene
  is kept when a refGene start lies within 1 kb of its listed start site: 425
  of the 633 rows, 208 dropped.

The values are transformed with `arcsinh`, then each gene is clipped to its own
1st and 99th percentile over the 445 individuals (2.2% of the values change).
The clip uses all individuals and is part of the phenotype definition. Of the
variance in this table of 425 genes by 445 individuals, 0.944 lies between
genes and 0.056 within genes.

### Models

Every model sees only the individuals of its training folds. For each gene the
inputs are the SNPs within 100 kb on either side of the transcript start with a
minor allele frequency of at least 0.05 among the training individuals,
standardized with the training mean and standard deviation. The table of stored
SNPs (minor allele frequency of at least 0.01 over all 445 individuals) has
between 217 and 1,593 SNPs in the window of a gene, median 893.

- Gene mean: the training mean of the gene.
- Ridge: dual form; the penalty is chosen by exact inner 5-fold CV over 11
  values from 0.01 p to 1,000 p, with p the number of SNPs.
- Elastic net: scikit-learn, l1 ratio 0.5, 12 penalties on a path that stops at
  5% of the largest one (kept short to bound the run time), chosen by the same
  inner folds.
- MLP: one hidden layer of 16 units on the same standardized SNPs, full-batch
  AdamW at learning rate 0.01. Weight decay (0.1 or 1) and the number of epochs
  (up to 100) are chosen on 3 of the 5 inner folds. Run on every fourth gene.
- Sequence CNN: one-hot window of 1,024 bp around the transcript start, read in
  the direction of the gene, with the alleles of both haplotypes applied. A
  shared convolution tower runs over the two haplotypes and the outputs are
  added (17,745 parameters). It is trained with AdamW for 800 steps of 128
  random (individual, gene) cells across all 425 genes, and it is not given the
  gene's identity. Because it has seen every gene in training, its across-gene
  score shows fit to those genes, not transfer to new ones. Run on one
  held-out fold (fold 0) per seed.

Nothing is pretrained.

### Evaluation and controls

Outer folds: 5-fold CV over individuals, stratified by super population, seeds
0, 1 and 2 (the seed changes the folds, the inner folds, the initialization and
the shuffle). Predictions are pooled over the folds, so each individual is
predicted once per seed. For each gene and seed the score is the Pearson
correlation between predicted and observed values over individuals. The tables
give the mean over genes of that correlation averaged over seeds, with a 95%
bootstrap interval over genes (2,000 resamples), and the number of genes with r
at or above 0.2 in each seed (mean over seeds, with the range). "R2 against the
gene-mean model" is, per gene, 1 minus the squared error of the model divided by
that of the gene-mean model on the same individuals, averaged over seeds and
then over genes.

A gene whose prediction is the same for every scored individual has no
correlation. It counts as r = 0 in the mean over genes, as it does in its
within-gene R2. This happens to an elastic net that keeps no SNP, to the gene-mean
model on a single fit and to a CNN that returns one value. Every results file
records `n_constant_by_seed` and `n_genes_scored` for each row, and the tables
that hold such genes show the count. The pooled tables have none, because each
fold has its own training mean.

The variance is split into a between-gene part and a within-gene part
(`SS_total = SS_between + SS_within`, sums over genes and individuals). R2 is
reported for each part on the held-out individuals of one seed, then averaged
over seeds. Within a gene, observations and predictions are both centered on
their own means before the within part is scored, so a constant offset of a
gene counts in the between part only. "Across-gene r" is the correlation of the
per-gene predicted means with the observed means.

- Shuffled genotype: the rows of the genotype matrix are permuted across
  individuals (one permutation per seed) before any fit, with the same folds.
  Expression stays with its person, so everything is kept except the link
  between genotype and expression.
- Training size: 50, 100, 200 and all training individuals, same test folds.
- Ancestry shift: 5-fold CV inside the European individuals, and one fit on all
  European individuals tested on the 87 African individuals. The African
  comparator for no signal comes from the shuffled run.
- Plausible-signal genes: the inner-CV R2 of the elastic net at its best penalty
  is computed inside each training set. The threshold is its 95th percentile in
  the shuffled-genotype runs. A gene is selected in a fold when its value is
  above the threshold. Its held-out correlation uses only the individuals of
  folds that selected it, and a gene needs at least 3 selecting folds and 100
  such individuals.

## Limits

- One chromosome (22, 425 genes) and one cell type: lymphoblastoid cell lines,
  which are transformed cells grown in culture. There is no brain or other
  tissue, and nothing here says how a person's own tissues behave.
- 445 individuals, 80% of European ancestry (358). The African group is 87 people
  from one population (YRI), so the ancestry test says little about other
  populations.
- The models are small: ridge, elastic net and a 16-unit MLP on a 100 kb cis
  window, and a CNN of 17,745 parameters on a 1,024 bp window trained for 800
  steps. A larger sequence model trained for longer could do better. This study
  does not test one.
- Only the cis window is used: no trans effects, no variants beyond 100 kb, no
  variants rarer than 5% in the training rows, no indels or structural variants.
- The expression values come from one processing pipeline (RPKM with PEER
  correction) and are transformed and clipped with the quantiles of all 445
  individuals before any split. A clip fitted on training rows only would give
  slightly different values.
- The three seeds change the folds and the initial values, not the people, so
  the intervals over genes do not capture the uncertainty from having sampled
  these 445 individuals.

## License

Apache-2.0, see `LICENSE`.
