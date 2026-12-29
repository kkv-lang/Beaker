# Beaker

## Copyright and licenses

This project does **not** contain an explicit project-author copyright notice
in the source files. The repository root carries the GNU General Public License
v3.0, in [`LICENSE`](./LICENSE), and that license governs Beaker's code unless
a file or directory states otherwise. No copyright owner should be inferred
from the license text, and contributors should preserve any notice attached to
their own contributions.

The cloned ProteinGym repository is MIT-licensed. Its MIT notice and copyright
are retained in [`ProteinGym/LICENSE`](./ProteinGym/LICENSE) and
[`data/ProteinGym/LICENSE`](./data/ProteinGym/LICENSE). The ProteinGym
repository requests citation of the [ProteinGym 2023 NeurIPS
paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/cac723e5ff29f65e3fcbb0739ae91bee-Paper-Datasets_and_Benchmarks.pdf)
when used:

```bibtex
@inproceedings{notin2023proteingym,
  title={ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design},
  author={Notin, Pascal and Kollasch, Aaron and Ritter, Daniel and van Niekerk, Lood and Paul, Steffanie and Spinner, Han and Rollins, Nathan and Shaw, Ada and Orenbuch, Rose and Weitzman, Ruben and Frazer, Jonathan and Dias, Mafalda and Franceschi, Dinko and Gal, Yarin and Marks, Debora},
  booktitle={Advances in Neural Information Processing Systems},
  volume={36},
  pages={64331--64379},
  year={2023},
  publisher={Curran Associates, Inc.},
  url={https://proceedings.neurips.cc/paper_files/paper/2023/file/cac723e5ff29f65e3fcbb0739ae91bee-Paper-Datasets_and_Benchmarks.pdf}
}
```

Not every item inside the ProteinGym clone has the same terms:

- **AIDO**: its code is covered by the
  [GenBio AI Community License Agreement](./ProteinGym/proteingym/baselines/AIDO/LICENSE).
  That agreement limits use to non-commercial purposes and requires its
  attribution notice and a "Powered by GenBio AI" display for redistribution.
- **PoET**: source code is MIT-licensed in
  [`ProteinGym/proteingym/baselines/PoET/LICENSE`](./ProteinGym/proteingym/baselines/PoET/LICENSE).
  Its model weights are separately described by the PoET README as
  CC BY-NC-SA 4.0, academic-use-only. The weights are not MIT-licensed.
- **kermut**: source code is MIT-licensed in
  [`ProteinGym/proteingym/baselines/kermut/LICENSE`](./ProteinGym/proteingym/baselines/kermut/LICENSE).
- Other vendored baseline code can carry per-file or per-directory notices.
  Preserve those notices and review the applicable terms before redistributing
  or using them commercially.

The clinical and DMS benchmark files contain assembled and curated third-party
data. The MIT license on the ProteinGym repository's code is not proof that
every underlying assay, sequence annotation, model output, or source record has
identical reuse terms. Review the original assay/source terms and any upstream
database restrictions before commercial redistribution or publication.

Beaker currently uses ProteinGym clinical CSV sequences and labels for model
training and evaluation. It does not relicense that data, and this README does
not claim that all upstream data is unrestricted. If you redistribute this
project, retain all applicable license and attribution files, including nested
third-party notices.

Beaker compares protein variant sequences and estimates pathogenicity for
supported single-amino-acid substitutions.

## What Beaker can do

Provide a candidate sequence and, for variant scoring, its wild-type reference.
Beaker can:

- Identify substitutions, insertions, deletions, and other sequence changes.
- Report sequence lengths and ESM-2 embedding shifts.
- Estimate a pathogenicity score and thresholded class for **one substitution**.
- Rank multiple FASTA candidates by predicted pathogenicity.
- Summarize residue frequencies at substituted sites when you provide an A3M or
  Stockholm alignment.

The Streamlit app displays these results alongside the input. The same
structured results are available from the command line.

## Limits to keep in mind

- A wild-type reference is required for sequence comparison and variant scoring.
- The classifier scores **single substitutions only**. Indels and multiple
  changes can be compared, but do not receive a classifier score.
- The model has binary clinical labels, not continuous assay-fitness targets;
  `pred_reg` is unavailable.
- Conservation is only calculated when an alignment is supplied.
- Beaker does not currently predict or display 3D protein structures, or model
  effects at protein-complex interfaces.
- The reported probability is not calibrated as an individual's clinical risk.

## Accuracy and evaluation

The dataset contains **62,727 real ProteinGym clinical variants across 2,525
proteins**. Training, validation, and test splits are grouped by protein to
reduce leakage from variants of the same protein appearing in multiple splits.
With the current seed, the splits contain 48,822 training rows, 7,531 validation
rows, and 6,374 test rows.

The saved checkpoint's validation metrics at the default 0.5 threshold are:

| Metric | Validation result |
| --- | ---: |
| Accuracy | **78.40%** |
| ROC-AUC | **0.8579** |
| PR-AUC | **0.8916** |
| Matthews correlation coefficient | **0.5632** |

An earlier evaluation reported **80.12% accuracy on 6,374 held-out test
variants**. That test result is not saved in the checkpoint or in a repository
evaluation report, so it cannot be independently audited from the checked-in
artifacts. For that test split, always predicting the positive class would be
about 55.8% accurate.

### How to interpret these numbers

The protein-grouped split and held-out test are useful evidence that the model
learns beyond simply seeing other variants from the same protein. The model
uses a frozen ESM-2 encoder with a trained classification head, and training
uses the real benchmark labels rather than generated variants.

These results are **not a clinical validation**. Benchmark labels can be noisy,
pretraining data may overlap public protein sequences, and performance on a
different population or dataset may be lower. The sigmoid score is not
calibrated, so a score of 0.8 should not be interpreted as an established 80%
chance of pathogenicity. Use Beaker for research prioritization, not diagnosis
or treatment decisions.

## Run the app

Install the project dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The default checkpoint is
[`checkpoints/proteingym_mutation_predictor.pt`](./checkpoints/proteingym_mutation_predictor.pt).
The app supports single-candidate scoring and batch FASTA ranking.

## Use the command line

Score a candidate with a wild-type reference:

```bash
python -m src.predict \
  --candidate candidate.fasta \
  --wild-type wild_type.fasta \
  --checkpoint checkpoints/proteingym_mutation_predictor.pt
```

Rank candidates from a multi-record FASTA:

```bash
python -m src.predict \
  --candidates-fasta candidates.fasta \
  --wild-type wild_type.fasta \
  --checkpoint checkpoints/proteingym_mutation_predictor.pt
```

Legacy single-substitution inference is also supported:

```bash
python -m src.predict \
  --fasta wild_type.fasta \
  --mutation A123V \
  --checkpoint checkpoints/proteingym_mutation_predictor.pt
```

## Train

ProteinGym clinical CSVs are under
`data/ProteinGym/downloads/clinical_ProteinGym_substitutions`. To train using
all available rows:

```bash
python -m src.train \
  --data_path data/ProteinGym/downloads/clinical_ProteinGym_substitutions \
  --checkpoint_path checkpoints/mutation_predictor.pt \
  --pooling_mode mutation \
  --max_train_samples 0
```

The saved Beaker checkpoint uses the pretrained
`facebook/esm2_t6_8M_UR50D` encoder with its backbone frozen and mutation-site
pooling. Training defaults to mean pooling, so `--pooling_mode mutation` is
specified above to match the saved checkpoint configuration. The trainer keeps
the best validation checkpoint and writes a separate `.resume` checkpoint for
interruption recovery.

To resume for a fixed duration, add:

```bash
--resume_checkpoint checkpoints/mutation_predictor.pt \
--training_minutes 10
```
