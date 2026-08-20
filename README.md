# Titanic — Machine Learning from Disaster

Análisis completo y modelo de clasificación binaria para la competencia [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic) de Kaggle: predecir si un pasajero sobrevivió al hundimiento a partir de su clase de boleto, sexo, edad, tarifa y composición familiar.

**Notebook principal:** [`notebooks/Titanic_Analisis_Completo.ipynb`](notebooks/Titanic_Analisis_Completo.ipynb) — ya ejecutado, con todos los outputs (tablas, gráficos, métricas) embebidos. Ábrelo directamente en GitHub o en Jupyter, no necesitas correrlo para ver los resultados.

## Por qué este problema importa más allá del ejercicio de Kaggle

Estructuralmente, es idéntico a un **modelo de riesgo/propensión binario aplicado a personas**: variables demográficas y socioeconómicas, una etiqueta binaria desbalanceada, y la necesidad de explicar el modelo — no solo maximizar una métrica. El mismo tratamiento metodológico (EDA con pruebas estadísticas, control de fugas de información, comparación honesta contra un baseline, análisis de errores, y una sección explícita de **equidad entre subgrupos**) es el que aplicaría en un caso real de riesgo crediticio, propensión de abandono o focalización social — de hecho, sigue el mismo estándar que el proyecto de [riesgo de pobreza con ENAHO](../riesgo-pobreza-enaho) de este mismo portafolio.

## Nota sobre la fuente de datos

Se intentó el flujo exacto sugerido (`kagglehub.competition_download('titanic')`), pero en este entorno de ejecución falla con `UnauthenticatedError`: requiere un `kaggle.json` válido y haber aceptado las reglas de la competencia en kaggle.com — credenciales que no están disponibles aquí ni deberían compartirse por chat.

Para poder entrenar y **generar el submission real**, se usaron mirrors públicos verificados, idénticos a los archivos oficiales de Kaggle:
- `train.csv` (891 filas, con `Survived`) — mismas columnas y filas que el oficial.
- `test.csv` (418 filas, `PassengerId` 892–1309, sin `Survived`) — es el **archivo de test oficial de la competencia**, confirmado por el rango de `PassengerId`.

Ver la sección "Cómo reproducir con tus propias credenciales de Kaggle" más abajo para replicar esto con `kagglehub` cuando quieras.

## Resultados

### Comparación de modelos (5-fold CV, antes de tuning)

| Modelo | CV Accuracy | CV ROC-AUC | Holdout Accuracy |
|---|---|---|---|
| Regresión logística | 0.820 | 0.872 | 0.844 |
| SVM (RBF) | 0.822 | 0.871 | 0.838 |
| **Random Forest** | **0.829** | 0.886 | 0.821 |
| **Gradient Boosting** | 0.824 | **0.889** | 0.816 |
| KNN | 0.802 | 0.857 | 0.788 |

Baseline ingenuo ("todas las mujeres sobreviven, todos los hombres no"): **0.777** de accuracy en holdout — cualquier modelo por debajo de esto no estaría aportando valor real. Los cinco modelos lo superan.

Se afinaron con `GridSearchCV` los dos modelos con mejor CV accuracy (Random Forest y Gradient Boosting).

### Modelo final: Gradient Boosting (afinado)

| Métrica (holdout, 20%) | Valor |
|---|---|
| Accuracy | 0.810 |
| ROC-AUC | 0.850 |
| Precision (sobrevivió) | 0.80 |
| Recall (sobrevivió) | 0.68 |
| F1 (sobrevivió) | 0.73 |

Mejores hiperparámetros: `learning_rate=0.03`, `max_depth=4`, `n_estimators=100`.

**Variables más importantes (permutación, sobre variables originales):** `Title` domina claramente (caída de ~21.8 puntos de accuracy al permutarla), seguida de `Pclass` (~4.9pp), `Age` (~2.8pp) y `FamilySize` (~2.3pp). Confirma cuantitativamente lo que muestra el EDA: título social (que codifica sexo + edad + estatus) es el predictor más fuerte, muy por encima de cualquier otra variable individual.

### Análisis de equidad por subgrupo (AUC)

| Pclass | n (holdout) | AUC |
|---|---|---|
| 2 | 34 | 0.918 |
| 3 | 100 | 0.794 |
| 1 | 45 | 0.734 |

El modelo predice notablemente peor dentro de primera clase (AUC 0.73) que en segunda (0.92) — con una submuestra pequeña (n=45), pero es exactamente el tipo de chequeo que se debe reportar en cualquier modelo de riesgo aplicado a personas, no solo el AUC/accuracy global.

### Honestidad sobre el leaderboard de Kaggle

Si ves scores de 1.0 en el leaderboard público de Titanic, son casi siempre filtraciones de las etiquetas reales del Titanic (públicas desde hace más de un siglo), no modelos genuinos. **0.81–0.84 de accuracy en holdout es un resultado sólido y realista** para un modelo entrenado únicamente con las variables de la competencia.

## Qué hace el notebook, sección por sección

1. **Contexto y pregunta de negocio.**
2. **Carga de datos y calidad de datos**: tabla de % de missing por columna y la lógica de qué hacer con cada una (`Cabin` → indicador binario, `Age` → imputación por título, `Embarked` → moda).
3. **EDA**: supervivencia por sexo, clase, puerto, tamaño de familia; distribuciones de edad y tarifa; heatmap de correlaciones.
4. **Pruebas estadísticas**: chi-cuadrado para categóricas (`Sex`, `Pclass`, `Embarked`) y Mann-Whitney U para numéricas (`Age`, `Fare`) contra `Survived`, para no basar el feature engineering solo en la lectura visual del EDA.
5. **Feature engineering**: `Title` (extraído de `Name`), `FamilySize`, `IsAlone`, `HasCabin`, bins de edad/tarifa — con la validación de por qué cada una aporta señal.
6. **Pipeline de preprocesamiento** (`ColumnTransformer`: imputación + escalado + one-hot), para evitar fugas de información entre folds.
7. **Baseline + comparación de 5 modelos** con validación cruzada estratificada (accuracy, ROC-AUC, F1).
8. **Ajuste de hiperparámetros** (`GridSearchCV`) sobre los 2 mejores modelos + curva de aprendizaje del modelo final.
9. **Evaluación**: matriz de confusión, curva ROC, curva Precision-Recall, importancia por permutación.
10. **Análisis de errores**: casos concretos de falsos positivos/negativos con mayor confianza del modelo, y lectura de por qué ocurren.
11. **Análisis de equidad** por clase y puerto de embarque.
12. **Reentrenamiento final con el 100% de `train.csv`** y generación de `data/processed/submission.csv` sobre el `test.csv` oficial.
13. **Conclusiones y próximos pasos** (qué se haría distinto en un caso de negocio real: stacking, señal adicional de `Ticket`, calibración de probabilidades, documentación de *intended use*).

## Estructura del repositorio

```
titanic-kaggle/
├── data/
│   ├── raw/train_full.csv       # mirror del train.csv oficial (891 filas)
│   ├── raw/test.csv              # test.csv OFICIAL de Kaggle (418 filas, PassengerId 892-1309)
│   └── processed/submission.csv  # listo para subir a Kaggle
├── notebooks/
│   └── Titanic_Analisis_Completo.ipynb   # notebook principal, ya ejecutado
├── reports/figures/               # todas las figuras del notebook, exportadas en PNG
├── src/                            # versión modular del pipeline (scripts reutilizables)
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict_submission.py
├── models/titanic_model_final.pkl  # modelo final (Gradient Boosting) serializado
├── build_notebook.py               # genera el notebook desde código (reproducibilidad)
└── requirements.txt
```

## Cómo reproducir

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/Titanic_Analisis_Completo.ipynb
```

O vía los scripts modulares en `src/`:

```bash
python -m src.train
python -m src.evaluate
python -m src.predict_submission --test-csv data/raw/test.csv
```

## Cómo reproducir con tus propias credenciales de Kaggle

```bash
pip install kagglehub
python -c "
import kagglehub, shutil
path = kagglehub.competition_download('titanic')
shutil.copy(f'{path}/train.csv', 'data/raw/train_full.csv')
shutil.copy(f'{path}/test.csv', 'data/raw/test.csv')
"
```

Necesitas un token de la Kaggle API (Account → Create New API Token en kaggle.com → guarda `kaggle.json` en `~/.kaggle/kaggle.json`) y haber aceptado las reglas de la competencia "Titanic" en kaggle.com. El resto del pipeline funciona idéntico, ya que los archivos que usé son mirrors exactos de los oficiales.

## Limitaciones

- El dataset es pequeño (891 filas de entrenamiento) — la curva de aprendizaje en el notebook muestra que el modelo no se beneficiaría mucho de ajustar más hiperparámetros sin más datos.
- El desempeño desagregado por clase muestra una brecha de AUC entre subgrupos que, en un contexto de negocio real, ameritaría investigar antes de desplegar el modelo.
- No se hizo *ensembling/stacking* de los 5 modelos comparados; queda como próximo paso natural.

## Licencia

MIT (ver `LICENSE`). Los datos del Titanic son de dominio público / provistos por Kaggle bajo los términos de la competencia.
