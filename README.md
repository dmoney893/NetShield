
# Network Intrusion Detection - CSC 466 Final Project

## How to Run the Project

### 1. Requirements

- Python 3.10 or newer
- Visual Studio Code (recommended)
- Internet connection for the initial dataset download

### 2. Open the Project

1. Download the submitted project ZIP file.
2. Right-click the ZIP file and select **Extract All**.
3. Open Visual Studio Code.
4. Select **File > Open Folder**.
5. Select the extracted project folder containing the Python scripts and `requirements.txt`.
6. Open a terminal using **Terminal > New Terminal**.
7. Continue to Step 3 to create the virtual environment.

The `results/` folder contains previously generated evaluation metrics, graphs, confusion matrices, and model comparisons. These files can be reviewed without installing dependencies or retraining the models.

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
