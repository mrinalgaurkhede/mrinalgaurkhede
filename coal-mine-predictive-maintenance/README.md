# Coal Mine Predictive Maintenance

## Objective
Develop a machine-learning workflow to predict whether mining equipment may experience a failure within the next seven days. The target column used in the project is `failure_within_7_days`.

## Problem
Unexpected equipment failures can interrupt operations and increase maintenance costs. Predictive maintenance uses historical equipment observations to estimate near-term failure risk and support earlier intervention.

## Approach
1. Inspect the dataset, understand feature types, missing values, and target distribution.
2. Exclude identifier/time columns from model features where appropriate: `record_id`, `timestamp`, `mine_id`, `conveyor_id`, and `idler_id`.
3. Prepare numerical and categorical features using a fitted preprocessing transformer.
4. Train and evaluate a classification model; the project uses an AutoML/FLAML model artifact.
5. Persist the trained model and preprocessing transformer for inference.
6. Integrate inference into a FastAPI application with Pydantic request validation and a web interface.

## Technology
Python · Pandas · Scikit-learn · FLAML · Joblib/Pickle artifacts · FastAPI · Pydantic · HTML · CSS · JavaScript

## Application architecture
Browser form → FastAPI endpoint → Pydantic validation → preprocessing transformer → trained model → prediction response.

## Model artifacts
- `automl_model.pkl` — trained estimator artifact.
- `transformer.pkl` — fitted preprocessing transformer.

Only load pickle/joblib files from trusted sources. Serialized Python objects can execute code during loading. Keep Python and library versions compatible with the environment used for training.

## Evaluation
Add the actual train/test split, validation strategy, selected model, metrics (such as precision, recall, F1-score, ROC-AUC), and confusion matrix after verifying them from your experiment. Do not publish unverified performance numbers.

## Run locally
Document the exact environment and commands used in your repository. A typical FastAPI development command is:

```bash
uvicorn app:app --reload
```

Adjust the module path if your application entry point differs.

## Future improvements
- Add automated tests for valid, missing, and malformed inputs.
- Track model and preprocessing versions together.
- Add structured logging and input validation.
- Monitor prediction distributions and model drift.
- Package the application with Docker.

## Repository status
Update this README with the final architecture, verified metrics, screenshots, and setup instructions before presenting the project as production-ready.
