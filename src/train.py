import pandas as pd
import yaml
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Cargar configuración
params = yaml.safe_load(open("params.yaml"))
estimators = params['train']['estimators']

def train():
    print("--- Iniciando AutoML ---")
    train_df = pd.read_csv("data/processed/train.csv")
    
    # Separar datos (Asumimos que la última columna es lo que queremos predecir)
    X_train = train_df.iloc[:, :-1]
    y_train = train_df.iloc[:, -1]
    
    best_model = None
    best_score = -float("inf")
    
    # Probar cada modelo de la lista
    for name in estimators:
        if name == "linear_regression":
            model = LinearRegression()
        elif name == "random_forest":
            model = RandomForestRegressor()
        elif name == "gradient_boosting":
            model = GradientBoostingRegressor()
        
        # Entrenar y evaluar
        model.fit(X_train, y_train)
        score = model.score(X_train, y_train)
        print(f"Modelo: {name} | Score: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_model = model
            
    # Guardar el ganador
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"--- Ganador guardado: {best_model} ---")

if __name__ == "__main__":
    train()