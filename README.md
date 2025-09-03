# CSC-480: AI-Driven Risk Insights

**Summary:** Applied classification/regression models to test a risk hypothesis: *Does feature selection improve generalization?* 
Includes a data-quality precheck and side-by-side evaluation of full vs. top-k features.

## What this shows
- Data quality checks (schema/nulls/duplicates)
- Supervised ML (Logistic Regression, RandomForest)
- Simple hypothesis test comparing performance with/without feature selection
- Reproducible metrics saved to JSON

## How to run
```bash
python3 -m venv .venv && source .venv/bin/activate    # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python main.py
```
Outputs:
- `metrics.json` with accuracy/F1 for each configuration
- `feature_importances.json` (for RandomForest)
