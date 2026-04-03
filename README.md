# QCML

Coursework repository for quantum computing and machine learning experiments.

The project contains two main experiment tracks:

- `notebooks/qrc_classification_vyron.ipynb`: quantum reservoir computing for MNIST digit classification with a Rydberg-chain model
- `notebooks/qrc_TimerTask_vyron.ipynb`: timer-task experiments with an Ising-model quantum reservoir

## Project Layout

```text
src/qcml/      Reusable Python modules extracted from the notebooks
notebooks/     Original experiment notebooks
data/          MNIST and other local datasets
figures/       Generated plots used in the notebooks and reports
reports/       PDF reports and lab handouts
```

## Python Modules

- `qcml.quantum`: shared operators, basis states, and tensor-product helpers
- `qcml.classification`: Rydberg-QRC feature generation and MNIST PCA preprocessing
- `qcml.models`: PyTorch baseline classifiers
- `qcml.training`: training loops and classification plotting helpers
- `qcml.timer_task`: Ising timer-task simulation and linear readout utilities

## Setup

Create an environment with the dependencies used in the notebooks:

```bash
pip install numpy scipy matplotlib scikit-learn torch torchvision tqdm
```

Then install the local package:

```bash
pip install -e .
```

## Notes

- The notebooks are still the primary experiment drivers.
- The reusable logic has been moved into `src/qcml/` so future work does not need to keep growing inside notebook cells.
- Dataset files under `data/` are kept in place.
