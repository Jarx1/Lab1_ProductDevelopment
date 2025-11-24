import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split

# Cargar configuración
params = yaml.safe_load(open("params.yaml"))
data_path = params['data']['filepath']
test_size = params['preprocess']['test_size']
random_state = params['preprocess']['random_state']

def preprocess():
    print(f"--- Procesando {data_path} ---")
    df = pd.read_csv(data_path)
    
    # 1. Limpieza básica (rellenar nulos y borrar duplicados)
    df = df.drop_duplicates()
    df = df.fillna(0)
    
    # 2. Convertir texto a números (Encoding)
    df = pd.get_dummies(df)
    
    # 3. Dividir en Entrenamiento y Prueba
    train, test = train_test_split(df, test_size=test_size, random_state=random_state)
    
    # Crear carpeta si no existe y guardar
    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)
    print("--- Datos procesados guardados en data/processed ---")

if __name__ == "__main__":
    preprocess()