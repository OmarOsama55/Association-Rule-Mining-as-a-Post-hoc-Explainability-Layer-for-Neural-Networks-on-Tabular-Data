# Association Rule Mining as a Post-hoc Explainability Layer for Neural Networks on Tabular Data

Code and results for the paper:

> O. O. Ahmed and W. Zakaria, "Association Rule Mining as a Post-hoc Explainability Layer for Neural Networks on Tabular Data," *2026 7th International Conference on Computing and Informatics (ICCI)*, Future University in Egypt, 2026 (to appear).

The method mines association rules from out-of-fold neural-network predictions, aggregates recurring rules across folds into reusable rule banks, selects a bank on a held-out subset, and explains each new prediction with a **direct** rule, a **fallback** rule, or an explicit **abstention**.

## Repository contents

| File | What it is |
|---|---|
| `Explain.ipynb` | Main pipeline on the cardiovascular dataset: baseline network, five-fold out-of-fold rule mining, Consensus-2/3 banks, bank selection, example explanations, comparison with SHAP, a surrogate tree and Anchors, bootstrap intervals, error split, threshold sensitivity, selection-bias check |
| `Explain2.ipynb` | The same pipeline replicated on the Adult Income dataset, ending with a reproducibility check against `reproducibility_reference_adult.json` |
| `run_anchors.py` | Runs Anchors (alibi) on the saved cardiovascular network and writes `anchors_real_summary.csv` and `example_anchors.csv` |
| `cardio_ids/` | Row IDs of the cardiovascular subsets and the script that rebuilds them from the Kaggle file (see *Data*) |
| `xai_adult_working_10k.csv`, `xai_adult_selection_1500.csv` | Adult Income working set (D_W) and selection set (D_S) |
| `nn_state.pt`, `X_train_np.npy`, `X_test_np.npy`, `feature_names.json`, `example_patients*.{npy,json}` | Saved cardiovascular network and inputs used by `run_anchors.py` |
| `FROZEN_RUN_explainability_20261109_214431/` | Frozen copy of the final cardiovascular run: selected direct and fallback rules, bank comparison, run summary |

## Results and paper tables

| Paper table | File(s) | Produced by |
|---|---|---|
| Table V – selected bank with 95% bootstrap intervals | `table4_bootstrap_ci_v2.csv` | `Explain.ipynb` |
| Table VI – network correct vs. misclassified records | `disagreement_subset_analysis_v2.csv`, `disagreement_subset_ci_v2.csv` | `Explain.ipynb` |
| Table VII – threshold sensitivity | `threshold_sensitivity_sweep_v2.csv` | `Explain.ipynb` |
| Table VIII – selection-bias check | `selection_bias_nested.csv`, `selection_bias_splithalf.csv`, `selection_bias_stability.csv` | `Explain.ipynb` |
| Table IX – comparison with SHAP, Anchors, surrogate tree | `xai_method_comparison.csv`, `anchors_real_summary.csv` | `Explain.ipynb`, `run_anchors.py` |
| Table X – three illustrative patients | `qualitative_examples.csv`, `example_anchors.csv` | `Explain.ipynb`, `run_anchors.py` |
| Table XI – Adult Income replication | `*_adult.csv` | `Explain2.ipynb` |

The notebooks are stored with their outputs from the runs reported in the paper.

## Data

**Cardiovascular Disease dataset** (S. Ulianova, Kaggle). Its license on Kaggle is listed as *Unknown*, so the data is **not** redistributed here. To rebuild the exact subsets used in the paper:

1. Download `cardio_train.csv` from https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
2. Run:
   ```bash
   python cardio_ids/make_cardio_subsets.py path/to/cardio_train.csv .
   ```
   This writes `cardio_balanced_10k.csv` (D_W) and `cardio_final_test_1500.csv` (D_S) to the repository folder, byte-identical to the files used in the paper. Records with implausible blood-pressure values are removed inside the notebook, as described in the paper.

**Adult Income dataset**: B. Becker and R. Kohavi, "Adult," UCI Machine Learning Repository, 1996, https://doi.org/10.24432/C5XW20. Licensed under CC BY 4.0. The two `xai_adult_*.csv` files are balanced subsets derived from it.

## How to run

1. Install the packages in `requirements.txt` (Python 3.11).
2. Rebuild the cardiovascular subsets (see *Data*).
3. Run `Explain.ipynb` from top to bottom.
4. Run `run_anchors.py` from the repository folder (it needs `alibi`; installing it in a separate environment avoids changing the versions used by the notebooks), then re-run the comparison cells of `Explain.ipynb`.
5. Run `Explain2.ipynb` from top to bottom. Its last cell compares the results with `reproducibility_reference_adult.json` and prints `PASS` when they are identical.

Random seeds are fixed and execution is deterministic on CPU.

## How to cite

If you use this code, please cite our paper:

> O. O. Ahmed and W. Zakaria, "Association Rule Mining as a Post-hoc Explainability Layer for Neural Networks on Tabular Data," in *2026 7th International Conference on Computing and Informatics (ICCI)*, Cairo, Egypt, 2026 (to appear).

```bibtex
@inproceedings{ahmed2026armxai,
  author    = {Ahmed, Omar Osama and Zakaria, Wael},
  title     = {Association Rule Mining as a Post-hoc Explainability Layer for Neural Networks on Tabular Data},
  booktitle = {2026 7th International Conference on Computing and Informatics (ICCI)},
  address   = {Cairo, Egypt},
  publisher = {IEEE},
  year      = {2026},
  note      = {To appear}
}
```

GitHub also shows a **"Cite this repository"** button generated from `CITATION.cff`.
