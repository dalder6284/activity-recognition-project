# activity-recognition-project
Classifying human activities from smartphone sensor data using machine learning.

## Part 1: data and logistic regression baseline

Open this folder in VS Code with Python 3.11 or newer and the Python and Jupyter extensions.
From the VS Code terminal, create the environment and download the official data:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m har_data

On Windows, activate with .venv\Scripts\activate in Command Prompt, or use the environment's Python directly.
If the command-line download is unavailable, use the
[official UCI download](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
and save the downloaded outer ZIP as data/uci-har.zip. Keep it zipped.

Open part1_data_and_baseline.ipynb, select the .venv Python kernel, and choose **Run All**.
The notebook uses the official training partition only.

### Shared inputs for the model notebooks

    from har_data import load_split, validation_splits

    train = load_split("train")
    folds = validation_splits(train)

    # Pass folds as cv=folds to scikit-learn's model selection functions.
    # train.X is the feature table; train.y is the corresponding activity ID.
    # train.subjects is for grouping and is kept separate from train.X.

Use the same ordered rows and fixed folds for all development models. The
folds in validation_folds.csv assign each participant to exactly one validation fold.
Use macro F1 as the primary metric and report accuracy alongside it.
Fit preprocessing inside each training fold. Call load_split("test") only after
model and hyperparameter selection, for the final held-out evaluation.

Dataset by Reyes-Ortiz et al., [UCI Machine Learning Repository](https://doi.org/10.24432/C54S4K),
licensed under CC BY 4.0.
