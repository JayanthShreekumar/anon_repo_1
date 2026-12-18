# PIC-VAE

Anonymous research artifact containing the project website and implementation.
The paper is embedded in `index.html`; its local PDF is `assets/paper.pdf`.

## Source layout

- `main.py`, `models/`, `losses/`, `data/`, `exp/`, and `utils/`: PIC-VAE training,
  validation, streaming prediction, anomaly scoring, and checkpoint handling.
- `configs/r30.toml`: the reported drone-model configuration, with its boundary
  CSV path set to the preprocessing output below. Model hyperparameters are unchanged.
- `configs/wr_engine_graph.toml`: another example drone configuration.
- `RQ1/`: nominal prediction exports.
- `RQ2/`: synthetic single-node anomaly evaluation and persistence.
- `RQ3/`: matched observational transitions and model-based counterfactuals.
- `RQ4/`: gate, no-gate, and oracle-gate comparisons using RQ2 corruptions.
- `RQ5/`: DAMADICS loading, splits, fault annotations, training, and evaluation.
- `moirai/`: shared graph-restricted Moirai adapter and its native Uni2TS dependency.
- `frontend/`: optional interactive streaming demonstration.
- `plots/`: figure-generation scripts using saved experiment outputs.
- `scripts/` and `tests/`: preprocessing, experiment helpers, and synthetic checks.

The recordings are included as losslessly compressed files under `datasets/`.
Checkpoints, experiment outputs, credentials, and Git history are excluded.
The export also omits exploratory notebooks and
the original machine-specific overnight launcher. Commands that consume saved
models or experiment outputs require those files from your own runs.

## Upload this repository

Download `picvae-website-code-and-data.zip` (approximately 134 MB) and extract it
on your computer. Publish the extracted contents, keeping `index.html`,
`styles.css`, `.nojekyll`, `.gitignore`, `assets/`, and the source/data folders at
the repository root. GitHub does not unpack an uploaded ZIP into a website or
source tree.

The package contains 313 files, so GitHub Desktop or Git is the simplest upload
method. GitHub's browser uploader accepts up to 100 files at a time; see the
[upload instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository).

Using GitHub Desktop:

1. Create a private repository on GitHub, or use the repository already created
   for this work. Clone it to your computer with GitHub Desktop.
2. Copy the extracted package contents into that clone, including `.gitignore`
   and `.nojekyll`. `index.html` must be at the top level.
3. In GitHub Desktop, review the changes, commit them to `main`, then click
   **Push origin**. Keep the dataset recordings compressed as provided.
4. In Anonymous GitHub, grant the connected account/app access to this repository
   and create an anonymized copy from its GitHub URL and `main` branch.
5. Share its website view for the landing page and its repository view for the
   code and datasets. The website view uses `anonymous.4open.science`;
   `github.io` is the separate GitHub Pages service.

Hosting the static page does not require installing Python dependencies or
unpacking the recordings. The unpack command below is for running the models.
For later updates, replace the changed files, commit, and push again. Keep
`index.html` and `assets/paper.pdf` together when updating the embedded paper.

## Environment and data

Use Python 3.12 and the dependencies in `requirements.yml` for PIC-VAE.

```bash
conda env create -f requirements.yml
conda activate vae-scm
```

| Dataset | Recordings | Original size | Gzip size |
| --- | ---: | ---: | ---: |
| WR train/validation/test | 47 | 194.3 MB | 32.7 MB |
| DAMADICS daily recordings | 25 | 399.2 MB | 89.9 MB |

Sizes use decimal MB. Each compressed recording is smaller than 3.8 MB, below
Anonymous GitHub's [8 MB per-file limit](https://anonymous.4open.science/faq).
The 72-file extraction was verified against the originals using SHA-256 hashes.

Unpack the datasets once before running the loaders:

```bash
python -B datasets/unpack.py
```

This verifies and restores all 72 recordings byte for byte. It fails if a target
file already exists or its checksum does not match. The compressed files are
tracked; extracted `.txt` files are ignored by Git. See `datasets/README.md`
for provenance, file counts, and checksums.

The drone loader reads whitespace-delimited telemetry files in
`datasets/wr_data/train`, `datasets/wr_data/val`, and `datasets/wr_data/test`.
Required channel names and graph structure are specified in the TOML files.
The 47 included drone recordings preserve the original train/validation/test split.

The 25 DAMADICS daily recordings are restored to `datasets/damadics/files`.
The split lists and actuator-1 fault intervals are included under `RQ5/`.
See `RQ5/README.md` for the dataset layout and protocol.

W&B requires your own authenticated account. No API keys are included.
Use offline or disabled logging when online logging is not needed.

## Drone model

From this repository's root, generate training-regime boundaries after providing
the recordings, then train:

```bash
python -B scripts/manual_wr_regime_boundaries.py \
  --data-dir datasets/wr_data --output-dir outputs/manual_regimes
python -B main.py --mode summary --graph configs/r30.toml
python -B main.py --graph configs/r30.toml --device cuda:0
```

Each training run saves its resolved configuration, normalization, and checkpoints
under `outputs/experiments/`. Evaluators use the checkpoint's recorded configuration.
Generate the validation corruption scales for a trained checkpoint before RQ2:

```bash
python -B -m utils.validation_regime_statistics --checkpoint PATH_TO_CHECKPOINT
python -B -m RQ2.common --checkpoint PATH_TO_CHECKPOINT --experiment persistence
python -B -m RQ4.run --checkpoint PATH_TO_CHECKPOINT --no-wandb
```

Run the temporal-only counterpart by setting `state_space.contemporaneous=false`
in a separate TOML and training that configuration. Keep the other settings matched.
RQ3 entrypoints provide `--help`; its counterfactual evaluation requires matched
transition pairs and the associated trained model, not just this source archive.

## DAMADICS

```bash
python -B -m RQ5.train --config RQ5/damadics.toml --device cuda:0 --no-wandb
python -B -m RQ5.evaluate --checkpoint PATH_TO_CHECKPOINT --split test --device cuda:0 --no-wandb
python -B -m RQ5.detect --checkpoint PATH_TO_CHECKPOINT --device cuda:0 --no-wandb
```

The training command includes validation and nominal testing. Recorded-fault
evaluation is a separate command. These examples train the supplied configuration;
they do not provide the pretrained models or cached results from the paper.

## Moirai baseline

Use a separate environment compatible with `moirai/uni2ts/pyproject.toml` because
Uni2TS has different Torch and NumPy requirements. In that environment, install
the bundled native package with `python -m pip install -e moirai/uni2ts`, plus
pandas, matplotlib, and wandb. Follow `moirai/README.md` for fine-tuning,
calibration, testing, and plotting commands.

Only the native source and package files needed by the adapter are bundled.
Its datasets, example checkpoints, notebooks, and Git history are excluded.
The Uni2TS source is unchanged, retains `moirai/uni2ts/LICENSE.txt`, and is checked
against `moirai/uni2ts/source_manifest.json`. Pretrained Moirai parameters are
obtained separately using the model identifier in `moirai/moirai.toml`.

## Local website and checks

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Open `http://localhost:8000/`. The static website uses `index.html`, `styles.css`,
and `assets/`; the Python source folders do not change its entry point.

```bash
python -B -m unittest discover -s tests -v
```

The Moirai-specific checks live in `moirai/tests/` and require its separate
environment. No training runs are needed for the synthetic checks.
