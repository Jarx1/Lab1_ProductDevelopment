import pandas as pd
import joblib
import json
import yaml
from sklearn.metrics import mean_absolute_error, r2_score

def evaluate():
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df.iloc[:, :-1]
    y_test = test_df.iloc[:, -1]
    
    model = joblib.load("models/best_model.pkl")
    predictions = model.predict(X_test)
    
    # Calcular métricas
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    metrics = {"mae": mae, "r2": r2}
    
    # Guardar archivo de métricas
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"--- Evaluación completa. R2: {r2:.4f} ---")

if __name__ == "__main__":
    evaluate()
    