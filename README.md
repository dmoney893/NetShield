
# Network Intrusion Detection - CSC 466 Final Project

## How to Run the Project

### 1. Requirements

- Python 3.10 or newer
- Visual Studio Code (recommended)
- Internet connection for the initial dataset download

### 2. Open the Project

Open the `Network-Intrusion-ML` folder in VS Code.

Open a terminal using **Terminal > New Terminal**.

### 3. Create a Virtual Environment

Run:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the Project

Run these commands in order:

```powershell
python explore_data.py
python preprocess_data.py
python baseline_model.py
python random_forest.py
python mlp_model.py
python final_evaluation.py
python error_analysis.py
```

The dataset is automatically downloaded from Hugging Face during the initial run.

### 6. View Results

After running the scripts:

- `results/` contains evaluation metrics, charts, and model comparisons.
- `models/` contains the trained machine-learning models.
- `data/` contains the processed dataset.

## Run Evaluation Without Retraining

If the processed dataset and trained model files are already included, run:

```powershell
python final_evaluation.py
python error_analysis.py
```

This evaluates the saved models without training them again.

## Dataset

UNSW-NB15:
https://huggingface.co/datasets/lacg030175/UNSW-NB15