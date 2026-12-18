# TAKEO-Discrete-Physical-AI

TAKEO Discrete Physical AI project.

## Start here

**[`takeo-unified-ai/`](takeo-unified-ai/) is the main and final version of this project. Please use this folder.**

It contains the unified model, physics code, training and prediction scripts, trained weights, metrics, and tests. See [`takeo-unified-ai/README.md`](takeo-unified-ai/README.md) for details.

## Run

Install the dependencies and run prediction with the included trained weights:

```bash
cd takeo-unified-ai
pip install torch numpy
python predict.py
```

To train the model:

```bash
cd takeo-unified-ai
python train.py
```

## Repository layout

| Folder | Description |
| --- | --- |
| [`takeo-unified-ai/`](takeo-unified-ai/) | **Main / final version. Start here.** |
| [`takeo-discrete-physical-ai/`](takeo-discrete-physical-ai/) | Earlier improved version, kept for reference. |
| [`physical_transformer/`](physical_transformer/) | Earlier physical transformer version, kept for reference. |
| [`TAKEO-Discrete-Physical-AI_original/`](TAKEO-Discrete-Physical-AI_original/) | Original version, preserved as-is. |
| [`physical_transformer_original/`](physical_transformer_original/) | Original physical transformer version, preserved as-is. |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions workflows. |

The earlier and original folders above are retained for reference; new use and development should go through `takeo-unified-ai/`.

## Results

| Metric | Before | Final (`takeo-unified-ai/`) |
| --- | ---: | ---: |
| MSE | 3.115 | 4.42e-07 |
| RMSE | — | 0.000664 |

The final version achieves **MSE 4.42e-07** and **RMSE 0.000664**, compared with the previous MSE of **3.115**.

## License

Apache License 2.0. See [LICENSE](LICENSE).
