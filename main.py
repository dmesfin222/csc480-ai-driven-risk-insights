import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def dq_check(df, expected_columns=None):
    return {
        'rows': int(len(df)),
        'nulls': {c: int(df[c].isnull().sum()) for c in df.columns},
        'duplicates': int(df.duplicated().sum()),
        'schema_ok': list(df.columns) == list(expected_columns) if expected_columns is not None else True
    }

def evaluate(X, y, feature_idx=None, model='logreg', seed=42):
    if feature_idx is not None:
        X = X[:, feature_idx]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    if model == 'logreg':
        pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))])
    else:
        pipe = Pipeline([('clf', RandomForestClassifier(n_estimators=300, random_state=seed))])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    return accuracy_score(y_te, pred), f1_score(y_te, pred), pipe

def main():
    data = load_breast_cancer()
    X, y, cols = data.data, data.target, data.feature_names
    df = pd.DataFrame(X, columns=cols)
    print("DQ:", dq_check(df, cols))

    results, importances = {}, {}
    for model in ['logreg','rf']:
        acc, f1, pipe = evaluate(X, y, model=model)
        results[f'all_{model}'] = {'accuracy': acc, 'f1': f1}
        if model == 'rf':
            rf = pipe.named_steps['clf']
            importances['all_features'] = {c: float(w) for c, w in zip(cols, rf.feature_importances_)}
    # Top-10 features
    if 'all_features' in importances:
        top_idx = np.argsort(list(importances['all_features'].values()))[::-1][:10]
    else:
        top_idx = np.arange(10)
    for model in ['logreg','rf']:
        acc, f1, _ = evaluate(X, y, feature_idx=top_idx, model=model)
        results[f'top10_{model}'] = {'accuracy': acc, 'f1': f1}

    with open('metrics.json','w') as f: json.dump(results, f, indent=2)
    if importances:
        with open('feature_importances.json','w') as f: json.dump(importances, f, indent=2)
    print("Saved metrics.json & feature_importances.json")

if __name__ == '__main__':
    main()
