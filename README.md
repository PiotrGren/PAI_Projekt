# Sequential Web User Classification from System Logs (BiLSTM vs. TCN)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/k--modes-6C757D" alt="k-modes">
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

Code and data pipeline behind the paper:

> T. Rak, **P. Greń**, M. Charytanowicz, *Sequential web user classification from system logs using BiLSTM and TCN*, **Scientific Reports**, 2026. [doi:10.1038/s41598-026-69324-6](https://doi.org/10.1038/s41598-026-69324-6)

The project classifies users of a web trading application into 3 behavioural classes. The input is a sequence of API events recorded in server-side logs, together with request timing metrics (API, application and database time). Each sequence holds up to 10 events.

Three models are compared:
- **BiLSTM**: event embeddings and a bidirectional LSTM, fused with a timing-feature MLP
- **TCN**: Temporal Convolutional Network over the same inputs
- **TabTransformer**: a flat, tabular baseline without sequence modelling

## Results

Stratified 80/20 split, 10 epochs. The BiLSTM and TCN numbers are as reported in the paper.

| Model | Accuracy | Macro F1 |
|---|---|---|
| **BiLSTM** | **0.9888** | **0.9908** |
| TCN | 0.9883 | 0.9904 |
| TabTransformer (flat baseline, this repo) | 0.7377 | 0.72 |

Sequence models outperform the flat baseline by a wide margin. This motivated the follow-up M.Sc. work on multimodal fusion with noisy simulated data and real e-commerce logs: [multimodal-user-intent-classification](https://github.com/PiotrGren/multimodal-user-intent-classification).

These results are a **proof of concept**. The source logs have no stable user or session identifier, so sequences were formed after grouping events by class (see the *Limitations* section of the paper).

## Pipeline

```
data/dataSQL/*.sql            PostgreSQL dumps from 29 load-test runs of the trading app
      │  data/parser.py       extract traffic / market / trade log tables
      ▼
data/dataCSV/data_*/          one folder of CSVs per run
      │  data/merger.py       standardise column names, merge tables per run
      ▼
data/dataMerged/data_*.csv
      │  dataPreparation/*_DataPrepare.ipynb   encode endpoints, build sequences, scale timings
      ▼
dataPreparation/data{BiLSTM,TCN,TabTransformer}/   NumPy arrays (X_seq, X_time, y)
      │  BiLSTM.ipynb · TCN.ipynb · TabTransformer.ipynb
      ▼
models/*.pt                   trained weights
```

`tempSolution/` contains exploratory clustering notebooks. `scripts.zip` is an archived snapshot of the scripts and the project documentation (PL).

## Running

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn jupyter
cd data && python parser.py && python merger.py && cd ..
# run the matching *_DataPrepare.ipynb, then BiLSTM.ipynb / TCN.ipynb / TabTransformer.ipynb
```

## Tech stack

Python · PyTorch · scikit-learn · pandas · NumPy · PostgreSQL · Jupyter

## Citation

```bibtex
@article{rak2026sequential,
  title   = {Sequential web user classification from system logs using BiLSTM and TCN},
  author  = {Rak, Tomasz and Gre{\'n}, Piotr and Charytanowicz, Ma{\l}gorzata},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-69324-6}
}
```

## Author

**Piotr Greń**. Co-authors of the paper: Tomasz Rak, Małgorzata Charytanowicz (Rzeszów University of Technology).
