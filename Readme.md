# Forest Prediction

## Overview
A machine learning project for predicting forest-related metrics using Random Forest algorithms.

## Features
- Data preprocessing and feature engineering
- Model training and evaluation
- Prediction capabilities
- Performance metrics visualization

## Installation
```bash
git clone https://01.tomorrow-school.ai/git/gyesserg/forest-prediction.git
# pre install venv
python3.13 -m venv venv
source venv/bin/activate

cd forest-prediction
pip install -r requirements.txt
```

## Usage
```python
# Full pipeline execution
python scripts/main.py

# Run predictions using last results/best_model.pkl
python scripts/main.py --predict

# help
python scripts/main.py --help
```

## Project Structure
```
forest-prediction/
├── data/                 # Raw datasets
├── scripts/              # Source code for preprocessing and model training
├── scripts/              # Executable scripts (main.py, etc.)
├── results/              # Output results and best_model.pkl
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation
```

## Requirements
See `requirements.txt` for dependencies.

## Results
```
700-800 MB VRAM/RAM NeuronVec 
                - "best_test_accuracy": 0.8861731843575419,
                - "test.csv" acc-score : mean 0.7095956206321716
5.5-6.0 GB VRAM/RAM other models
                - last acc score: 0.9458300079808459,
                - best acc score: 0.9519154030327215,
                - last test.csv acc score: "mean": 0.7829341888427734, ~param_tweaking+/-3%
                - best test.csv acc score: "mean": 0.8640962243080139,
```