# SVM Iris Classification

This repository contains a short, educational example that trains a Support Vector Machine (SVM) classifier on the Iris dataset. The analysis and runnable code live in the notebook `iris_svm.ipynb`.

**Notebook Overview**
- `iris_svm.ipynb` performs the following steps:
  - Import libraries: `numpy`, `matplotlib`, `seaborn`, and `scikit-learn` utilities.
  - Load the Iris dataset using `seaborn.load_dataset('iris')` and inspect it with `head()`, `describe()`, and `info()`.
  - Exploratory data analysis: pairplots and KDE plots to visualize feature relationships and distributions by species.
  - Prepare features `X` and target `y` (`species`), then split into training and test sets with `train_test_split(test_size=0.3, random_state=42)`.
  - Train a Support Vector Classifier (`sklearn.svm.SVC`) with default parameters and evaluate using `confusion_matrix` and `classification_report`.
  - Perform hyperparameter tuning using `GridSearchCV` over `C` and `gamma` (grid: `C=[0.1,1,10,100]`, `gamma=[1,0.1,0.01,0.001]`) and evaluate the best model.

**Requirements**
- Python 3.8+ recommended
- Primary libraries used in the notebook:
  - `scikit-learn`
  - `numpy`
  - `pandas` (optional; dataset is handled via seaborn)
  - `matplotlib`
  - `seaborn`
  - `jupyter` / `ipykernel`

Install the recommended packages in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install scikit-learn numpy pandas matplotlib seaborn jupyter
```

**How to run**
1. Start the notebook server from the repository root:

```bash
jupyter notebook iris_svm.ipynb
```

2. Run the cells sequentially. The notebook trains a baseline SVC, prints a confusion matrix and classification report for the test set, then performs GridSearchCV to tune `C` and `gamma` and evaluates the tuned model.

**Model & Tuning**
- Baseline model: `sklearn.svm.SVC()` with default kernel (RBF) and default hyperparameters.
- Hyperparameter grid used in the notebook:
  - `C`: [0.1, 1, 10, 100]
  - `gamma`: [1, 0.1, 0.01, 0.001]
- `GridSearchCV` is used to select the best combination based on cross-validation performance on the training set.

**Results**
- The notebook prints the confusion matrix and classification report for both the baseline and the tuned model. Open the notebook to view numeric metrics and plots.



