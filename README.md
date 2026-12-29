# Beaker
An AI model that can predict protein mutations in human cells

## Mutation pathogenicity pipeline

The `src` package contains a modular PyTorch and Hugging Face pipeline:

- `src/data_loader.py`: ProteinGym/CSV loading and mutation-centered ESM-2 tokenization
- `src/model.py`: pretrained ESM-2 encoder, mean-pooled sequence representations,
  and a trainable MLP classification head
- `src/train.py`: protein-grouped train/validation/test loop and best-validation
  checkpointing
- `src/predict.py`: standalone FASTA/mutation inference

The current best validation model is saved at
`checkpoints/proteingym_mutation_predictor.pt`.

The ProteinGym clinical substitution benchmark is cloned under
`data/ProteinGym`, and the 2,525 clinical CSV files are downloaded under
`data/ProteinGym/downloads/clinical_ProteinGym_substitutions`.

Install dependencies and train:

```bash
pip install -r requirements.txt
python -m src.train \
  --data_path data/ProteinGym/downloads/clinical_ProteinGym_substitutions \
  --checkpoint_path checkpoints/mutation_predictor.pt \
  --pooling_mode mean
```

To continue from a checkpoint for a fixed training duration, add
`--resume_checkpoint checkpoints/mutation_predictor.pt --training_minutes 10`.
The trainer keeps the best validation checkpoint at `--checkpoint_path` and
saves the latest completed-epoch model and optimizer state in a separate
`.resume` checkpoint for interruption recovery.

The default `mean` pooling follows the ProteinMutate-AI architecture vision:
ESM-2 encodes the original and mutated proteins, the sequence embeddings are
mean-pooled, and the MLP receives their concatenated embeddings and difference.
Use `--pooling_mode mutation` to instead extract the embedding at the mutation
position.

Run inference:

```bash
python -m src.predict \
  --fasta sequence.fasta \
  --mutation A123V \
  --checkpoint checkpoints/proteingym_mutation_predictor.pt
```

Updates going into Beaker 2.0

``` 
We hope to combine Beaker 1.0 protein predictions with Google's AlphaFold 2.0 so it can display future protein structures along with protein predictions
```



