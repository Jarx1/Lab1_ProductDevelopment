# Laboratorio 1: Pipeline de AutoML con DVC

# Cómo ejecutar este proyecto
Clonar el repositorio.

Crear un entorno virtual e instalar dependencias:
pip install dvc pandas scikit-learn pyyaml

Ejecutar el pipeline completo:
   dvc repro

#  Evolución y Resultados

El objetivo fue analizar cómo impacta el cambio de datos (Dataset v1 vs Dataset v2) en el rendimiento del modelo.

# Versión 1 (Dataset Original)
Dataset: dataset_v1.csv
Mejor Modelo: Random Forest
Métrica R2: 0.8071

# Versión 2 (Dataset Modificado/Evolución)
Dataset: dataset_v2.csv
Cambios realizados: Se eliminaron filas y se modificaron registros para simular limpieza/evolución.
Mejor Modelo: Random Forest
Métrica R2: 0.8017
