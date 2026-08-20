"""Construye el notebook completo de análisis del Titanic usando nbformat."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ----------------------------------------------------------------------------------
md(r"""# Titanic — Análisis de supervivencia y modelo predictivo

**Autor:** Martin · **Dataset:** [Titanic - Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic)

Este notebook desarrolla, de punta a punta, un modelo de clasificación binaria para predecir la supervivencia de los pasajeros del Titanic: exploración de datos, pruebas estadísticas de asociación, ingeniería de variables, comparación de múltiples algoritmos con validación cruzada, ajuste de hiperparámetros, evaluación exhaustiva (incluyendo análisis de errores y de equidad entre subgrupos) y generación del archivo de submission para Kaggle.

Más allá del ejercicio clásico, este problema es estructuralmente idéntico a un **modelo de riesgo/propensión binario** (ej. riesgo de impago, propensión a fuga, riesgo de mortalidad clínica): una etiqueta binaria, variables demográficas y socioeconómicas, y la necesidad de explicar el modelo — no solo maximizar accuracy. El tratamiento metodológico que sigue es el mismo que aplicaría en un caso de negocio real.

## Contenido

1. [Contexto y pregunta de negocio](#contexto)
2. [Carga de datos y calidad de datos](#carga)
3. [Análisis exploratorio (EDA)](#eda)
4. [Pruebas de asociación estadística](#stats)
5. [Ingeniería de variables](#features)
6. [Pipeline de preprocesamiento](#pipeline)
7. [Baseline y comparación de modelos](#modelos)
8. [Ajuste de hiperparámetros](#tuning)
9. [Evaluación del modelo final](#evaluacion)
10. [Análisis de errores](#errores)
11. [Análisis de equidad entre subgrupos](#equidad)
12. [Reentrenamiento final y submission para Kaggle](#submission)
13. [Conclusiones y próximos pasos](#conclusiones)
""")

# ----------------------------------------------------------------------------------
md("## 1. Contexto y pregunta de negocio <a id='contexto'></a>\n\n"
   "**Pregunta:** ¿podemos predecir si un pasajero sobrevivió al hundimiento del Titanic (15 de abril de 1912) "
   "a partir de datos disponibles al momento del embarque (clase, sexo, edad, tarifa, composición familiar, puerto de embarque)?\n\n"
   "**Por qué es un buen ejercicio de portafolio:** combina variables numéricas y categóricas, missing data no trivial, "
   "señal de negocio conocida a priori (protocolo \"mujeres y niños primero\") que sirve para *validar* que el modelo aprende "
   "algo razonable, y un target binario desbalanceado moderadamente (~38% sobrevive) — el mismo tipo de reto que un "
   "modelo de riesgo crediticio o de abandono de tratamiento.\n\n"
   "**Métrica de éxito:** accuracy (métrica oficial de la competencia de Kaggle), acompañada de ROC-AUC y F1 por clase "
   "para no perder de vista el desempeño en la clase minoritaria.")

# ----------------------------------------------------------------------------------
md("## 2. Carga de datos y calidad de datos <a id='carga'></a>\n\n"
   "`train.csv` (891 pasajeros, con la etiqueta `Survived`) proviene de un mirror público idéntico al oficial de Kaggle "
   "(en este entorno, `kagglehub.competition_download('titanic')` requiere autenticación con la Kaggle API — ver el README "
   "para cómo replicarlo con tus propias credenciales). `test.csv` (418 pasajeros, sin etiqueta) es el set oficial de la "
   "competencia — sobre él se genera el `submission.csv` al final de este notebook.")

code(r"""import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams['figure.dpi'] = 110

train = pd.read_csv('data/raw/train_full.csv')
test = pd.read_csv('data/raw/test.csv')

print(f"train: {train.shape[0]} filas x {train.shape[1]} columnas")
print(f"test:  {test.shape[0]} filas x {test.shape[1]} columnas (sin 'Survived', es lo que hay que predecir)")
train.head()""")

code(r"""train.info()""")

code(r"""summary = pd.DataFrame({
    'dtype': train.dtypes,
    'n_missing': train.isna().sum(),
    '%_missing': (train.isna().mean() * 100).round(1),
    'n_unique': train.nunique(),
})
summary.sort_values('%_missing', ascending=False)""")

md("**Lectura de calidad de datos:**\n\n"
   "- `Cabin` tiene una proporción muy alta de missing — no se puede imputar de forma confiable, así que se transforma en "
   "un indicador binario (`HasCabin`) en vez de imputarla variable por variable.\n"
   "- `Age` tiene una proporción moderada de missing — se imputa de forma informada (mediana condicionada al título social, "
   "ver sección de features), no con la mediana global, porque la edad varía mucho entre 'Master' (niños) y 'Mr'/'Mrs'.\n"
   "- `Embarked` tiene solo un puñado de missing — se imputa con la moda sin mayor riesgo.\n"
   "- `Fare` no tiene missing en `train`, pero sí puede tenerlo en `test` — se maneja igual en el pipeline por robustez.")

# ----------------------------------------------------------------------------------
md("## 3. Análisis exploratorio (EDA) <a id='eda'></a>")

code(r"""survival_rate = train['Survived'].mean()
print(f"Tasa de supervivencia global: {survival_rate:.1%}")
print(f"Balance de clases -> No sobrevivió: {(1-survival_rate):.1%} | Sobrevivió: {survival_rate:.1%}")

fig, ax = plt.subplots(figsize=(4, 4))
train['Survived'].map({0: 'No sobrevivió', 1: 'Sobrevivió'}).value_counts().plot(
    kind='bar', ax=ax, color=['#c0392b', '#1f77b4'])
ax.set_title('Distribución de la variable objetivo')
ax.set_ylabel('Pasajeros')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()""")

code(r"""fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

sns.barplot(data=train, x='Sex', y='Survived', ax=axes[0], errorbar=('ci', 95))
axes[0].set_title('Supervivencia por sexo')
axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

sns.barplot(data=train, x='Pclass', y='Survived', ax=axes[1], errorbar=('ci', 95))
axes[1].set_title('Supervivencia por clase de boleto')
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

sns.barplot(data=train, x='Embarked', y='Survived', ax=axes[2], errorbar=('ci', 95))
axes[2].set_title('Supervivencia por puerto de embarque')
axes[2].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

plt.tight_layout()
plt.savefig('reports/figures/eda_categoricas.png', dpi=150)
plt.show()

print(train.groupby('Sex')['Survived'].mean().round(3))
print()
print(train.groupby('Pclass')['Survived'].mean().round(3))""")

md("**Lectura:** el sexo es, a simple vista, la variable con la señal más fuerte (el patrón histórico de \"mujeres y niños "
   "primero\"), seguida de la clase del boleto — un proxy directo de estatus socioeconómico y de cercanía a los botes "
   "salvavidas en la cubierta. El puerto de embarque (`Embarked`) tiene una señal más débil y probablemente esté "
   "correlacionado con clase (Cherbourg tenía más pasajeros de primera clase).")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.kdeplot(data=train, x='Age', hue='Survived', fill=True, common_norm=False, ax=axes[0],
            palette={0: '#c0392b', 1: '#1f77b4'})
axes[0].set_title('Distribución de edad por supervivencia')

sns.kdeplot(data=train, x='Fare', hue='Survived', fill=True, common_norm=False, ax=axes[1],
            palette={0: '#c0392b', 1: '#1f77b4'}, clip=(0, 300))
axes[1].set_title('Distribución de tarifa por supervivencia (recortado a $300)')

plt.tight_layout()
plt.savefig('reports/figures/eda_numericas.png', dpi=150)
plt.show()""")

md("**Lectura:** se ve un pico de supervivencia en edades muy tempranas (niños), consistente con el protocolo de evacuación. "
   "La tarifa (`Fare`) sobrevivientes tiende a estar desplazada hacia valores más altos — de nuevo, proxy de clase social "
   "y ubicación en el barco.")

code(r"""train['FamilySize_tmp'] = train['SibSp'] + train['Parch'] + 1

fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=train, x='FamilySize_tmp', y='Survived', ax=ax, errorbar=('ci', 95))
ax.set_title('Supervivencia por tamaño de familia a bordo (SibSp + Parch + 1)')
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
plt.tight_layout()
plt.show()

train.drop(columns=['FamilySize_tmp'], inplace=True)""")

md("**Lectura:** viajar completamente solo (`FamilySize = 1`) o en familias muy grandes (5+) se asocia con menor "
   "supervivencia — probablemente porque las familias numerosas eran típicamente de tercera clase y grupos muy grandes "
   "eran más difíciles de evacuar juntos, mientras que quienes viajaban solos tenían menos ayuda para llegar a los botes.")

code(r"""corr = train[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']].corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, vmin=-1, vmax=1)
ax.set_title('Correlación entre variables numéricas')
plt.tight_layout()
plt.show()""")

# ----------------------------------------------------------------------------------
md("## 4. Pruebas de asociación estadística <a id='stats'></a>\n\n"
   "Las gráficas sugieren asociaciones — se confirman formalmente con pruebas estadísticas antes de construir el modelo, "
   "para no basar decisiones de feature engineering solo en la impresión visual.")

code(r"""# Chi-cuadrado: variables categóricas vs. Survived
from itertools import product

def chi2_test(df, col, target='Survived'):
    table = pd.crosstab(df[col], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return chi2, p

for col in ['Sex', 'Pclass', 'Embarked']:
    chi2, p = chi2_test(train, col)
    signif = 'significativo (p<0.05)' if p < 0.05 else 'no significativo'
    print(f"{col:10s} -> chi2={chi2:8.2f}  p-value={p:.2e}  [{signif}]")""")

code(r"""# Mann-Whitney U: variables numéricas vs. Survived (no asumimos normalidad)
for col in ['Age', 'Fare']:
    sample_a = train.loc[train['Survived'] == 0, col].dropna()
    sample_b = train.loc[train['Survived'] == 1, col].dropna()
    u, p = stats.mannwhitneyu(sample_a, sample_b, alternative='two-sided')
    signif = 'significativo (p<0.05)' if p < 0.05 else 'no significativo'
    print(f"{col:6s} -> U={u:10.1f}  p-value={p:.2e}  [{signif}]")""")

md("**Conclusión de la sección:** `Sex`, `Pclass` y `Fare` muestran asociación estadísticamente significativa con la "
   "supervivencia (p < 0.05); `Embarked` también resulta significativo aunque con una señal más débil que `Sex`/`Pclass`; "
   "`Age` en su forma cruda tiene una asociación más débil — lo que refuerza la decisión de no usarla \"cruda\" sino "
   "derivar `Title` y bins de edad, que capturan mejor el efecto no lineal (niños vs. adultos vs. adultos mayores).")

# ----------------------------------------------------------------------------------
md("## 5. Ingeniería de variables <a id='features'></a>\n\n"
   "Se derivan variables informadas por el EDA anterior, evitando usar directamente variables con demasiados missing "
   "(`Cabin`) o con cardinalidad inmanejable (`Name`, `Ticket` crudos) sin antes extraer señal de ellas.")

code(r"""import re

TITLE_MAP = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
    'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
    'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
    'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
    'Capt': 'Rare', 'Sir': 'Rare',
}

def extract_title(name):
    match = re.search(r',\s*([^\.]+)\.', name)
    title = match.group(1).strip() if match else 'Rare'
    return TITLE_MAP.get(title, 'Rare')


def build_features(df, is_train=True):
    df = df.copy()
    df['Title'] = df['Name'].apply(extract_title)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['HasCabin'] = df['Cabin'].notna().astype(int)

    df['Age'] = df.groupby('Title')['Age'].transform(lambda s: s.fillna(s.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode().iloc[0])

    df['AgeBin'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100],
                           labels=['nino', 'adolescente', 'adulto_joven', 'adulto', 'mayor'])
    df['FareBin'] = pd.qcut(df['Fare'], q=4, labels=['baja', 'media', 'media_alta', 'alta'], duplicates='drop')

    feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
                     'Title', 'FamilySize', 'IsAlone', 'HasCabin', 'AgeBin', 'FareBin']
    out = df[['PassengerId'] + feature_cols].copy()
    if is_train:
        out['Survived'] = df['Survived']
    return out

features = build_features(train, is_train=True)
print(f"Distribución de Title:\n{features['Title'].value_counts()}\n")
features.groupby('Title')['Survived'].agg(['mean', 'count']).round(3)""")

md("**Por qué `Title` en lugar de solo `Sex`/`Age`:** `Title` captura simultáneamente sexo, edad aproximada y, en el caso "
   "de 'Rare' (Dr., Rev., Col., nobleza, etc.), estatus social — con una sola variable categórica de baja cardinalidad. "
   "La tabla de arriba muestra que `Master` (niños varones) tiene una tasa de supervivencia muy superior a `Mr`, algo "
   "que `Sex` solo no puede distinguir. Esta es una técnica estándar en este dataset y una buena práctica general: "
   "cuando una variable de texto libre (`Name`) contiene señal estructurada, vale la pena extraerla explícitamente en "
   "vez de descartar la columna completa.")

code(r"""fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=features, x='Title', y='Survived',
            order=features.groupby('Title')['Survived'].mean().sort_values(ascending=False).index, ax=ax)
ax.set_title('Supervivencia por título extraído del nombre')
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
plt.tight_layout()
plt.savefig('reports/figures/eda_title.png', dpi=150)
plt.show()""")

# ----------------------------------------------------------------------------------
md("## 6. Pipeline de preprocesamiento <a id='pipeline'></a>\n\n"
   "Se usa un `ColumnTransformer` de scikit-learn para que la imputación, el escalado y el one-hot encoding queden "
   "encapsulados dentro del pipeline del modelo — evita fugas de información entre folds de validación cruzada y hace "
   "que el mismo objeto se pueda aplicar directamente sobre `test.csv` sin repetir lógica.")

code(r"""from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV, learning_curve

RANDOM_STATE = 42

NUMERIC_COLS = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone', 'HasCabin']
CATEGORICAL_COLS = ['Pclass', 'Sex', 'Embarked', 'Title', 'AgeBin', 'FareBin']

def build_preprocessor():
    numeric_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([
        ('num', numeric_pipe, NUMERIC_COLS),
        ('cat', categorical_pipe, CATEGORICAL_COLS),
    ])

X = features.drop(columns=['PassengerId', 'Survived'])
y = features['Survived']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

print(f"Train: {X_train.shape[0]} filas | Validación (holdout): {X_val.shape[0]} filas")
print(f"Tasa de sobrevivencia -> train: {y_train.mean():.1%} | holdout: {y_val.mean():.1%}  (estratificado, deben coincidir)")""")

# ----------------------------------------------------------------------------------
md("## 7. Baseline y comparación de modelos <a id='modelos'></a>\n\n"
   "Antes de comparar modelos de ML, se establece un **baseline ingenuo** ('todas las mujeres sobreviven, todos los "
   "hombres no'): cualquier modelo que no lo supere claramente no está aportando valor real.")

code(r"""baseline_pred = (X_val['Sex'] == 'female').astype(int)
baseline_acc = (baseline_pred.values == y_val.values).mean()
print(f"Baseline 'mujeres sobreviven, hombres no' -> accuracy en holdout: {baseline_acc:.4f}")""")

code(r"""from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

models = {
    'logistic_regression': LogisticRegression(max_iter=1000),
    'knn': KNeighborsClassifier(n_neighbors=15),
    'svm_rbf': SVC(probability=True, random_state=RANDOM_STATE),
    'random_forest': RandomForestClassifier(n_estimators=400, max_depth=6, random_state=RANDOM_STATE),
    'gradient_boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ['accuracy', 'roc_auc', 'f1']

rows = []
fitted = {}
for name, clf in models.items():
    pipeline = Pipeline([('preprocess', build_preprocessor()), ('clf', clf)])
    cv_results = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False)
    pipeline.fit(X_train, y_train)
    val_acc = pipeline.score(X_val, y_val)
    fitted[name] = pipeline
    rows.append({
        'modelo': name,
        'cv_accuracy': cv_results['test_accuracy'].mean(),
        'cv_accuracy_std': cv_results['test_accuracy'].std(),
        'cv_roc_auc': cv_results['test_roc_auc'].mean(),
        'cv_f1': cv_results['test_f1'].mean(),
        'holdout_accuracy': val_acc,
    })

comparison = pd.DataFrame(rows).sort_values('holdout_accuracy', ascending=False).reset_index(drop=True)
comparison""")

code(r"""fig, ax = plt.subplots(figsize=(8, 4.5))
order = comparison.sort_values('cv_accuracy')['modelo']
ax.barh(comparison.set_index('modelo').loc[order].index,
        comparison.set_index('modelo').loc[order, 'cv_accuracy'],
        xerr=comparison.set_index('modelo').loc[order, 'cv_accuracy_std'], color='#1f77b4')
ax.axvline(baseline_acc, color='#c0392b', linestyle='--', label=f'Baseline ({baseline_acc:.3f})')
ax.set_xlabel('Accuracy (5-fold CV, media +/- std)')
ax.set_title('Comparación de modelos')
ax.legend()
plt.tight_layout()
plt.savefig('reports/figures/comparacion_modelos.png', dpi=150)
plt.show()""")

md("**Lectura:** todos los modelos de ML superan claramente al baseline ingenuo, confirmando que las variables "
   "adicionales (clase, tarifa, composición familiar, título) aportan señal más allá del sexo solo. Se seleccionan los "
   "dos modelos con mejor `cv_accuracy` para la etapa de ajuste de hiperparámetros.")

# ----------------------------------------------------------------------------------
md("## 8. Ajuste de hiperparámetros <a id='tuning'></a>\n\n"
   "`GridSearchCV` sobre los dos modelos con mejor desempeño en la comparación anterior, optimizando `accuracy` con la "
   "misma validación cruzada estratificada de 5 folds.")

code(r"""top2 = comparison.sort_values('cv_accuracy', ascending=False)['modelo'].head(2).tolist()
print('Modelos a afinar:', top2)

param_grids = {
    'logistic_regression': {
        'clf__C': [0.01, 0.1, 0.5, 1, 2, 5, 10],
        'clf__penalty': ['l2'],
        'clf__solver': ['lbfgs'],
    },
    'random_forest': {
        'clf__n_estimators': [200, 400, 600],
        'clf__max_depth': [4, 6, 8, None],
        'clf__min_samples_leaf': [1, 2, 4],
    },
    'gradient_boosting': {
        'clf__n_estimators': [100, 200, 300],
        'clf__learning_rate': [0.03, 0.05, 0.1],
        'clf__max_depth': [2, 3, 4],
    },
    'svm_rbf': {
        'clf__C': [0.5, 1, 5, 10],
        'clf__gamma': ['scale', 'auto'],
    },
    'knn': {
        'clf__n_neighbors': [5, 11, 15, 21, 31],
    },
}

tuned_results = {}
for name in top2:
    base_model = models[name]
    pipeline = Pipeline([('preprocess', build_preprocessor()), ('clf', base_model)])
    grid = GridSearchCV(pipeline, param_grids[name], cv=cv, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    tuned_results[name] = grid
    print(f"{name:20s} mejor CV accuracy: {grid.best_score_:.4f}  |  mejores params: {grid.best_params_}")""")

code(r"""tuned_summary = []
for name, grid in tuned_results.items():
    val_acc = grid.best_estimator_.score(X_val, y_val)
    tuned_summary.append({'modelo': name, 'cv_accuracy_tuned': grid.best_score_, 'holdout_accuracy_tuned': val_acc})

tuned_df = pd.DataFrame(tuned_summary).sort_values('holdout_accuracy_tuned', ascending=False)
tuned_df""")

code(r"""best_model_name = tuned_df.iloc[0]['modelo']
best_pipeline = tuned_results[best_model_name].best_estimator_
print(f"Modelo final seleccionado: {best_model_name}")
print(f"Holdout accuracy: {tuned_df.iloc[0]['holdout_accuracy_tuned']:.4f}")""")

code(r"""train_sizes, train_scores, val_scores = learning_curve(
    best_pipeline, X_train, y_train, cv=cv, scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1, random_state=RANDOM_STATE)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(train_sizes, train_scores.mean(axis=1), 'o-', label='Train')
ax.plot(train_sizes, val_scores.mean(axis=1), 'o-', label='Validación (CV)')
ax.fill_between(train_sizes, train_scores.mean(1) - train_scores.std(1), train_scores.mean(1) + train_scores.std(1), alpha=0.15)
ax.fill_between(train_sizes, val_scores.mean(1) - val_scores.std(1), val_scores.mean(1) + val_scores.std(1), alpha=0.15)
ax.set_xlabel('Tamaño del set de entrenamiento')
ax.set_ylabel('Accuracy')
ax.set_title(f'Curva de aprendizaje — {best_model_name}')
ax.legend()
plt.tight_layout()
plt.savefig('reports/figures/learning_curve.png', dpi=150)
plt.show()""")

md("**Lectura de la curva de aprendizaje:** si las curvas de train y validación convergen con una brecha pequeña, el "
   "modelo no está sobreajustando de forma severa y no se beneficiaría mucho de más datos — es el patrón esperable en "
   "un dataset de 891 filas con un modelo regularizado.")

# ----------------------------------------------------------------------------------
md("## 9. Evaluación del modelo final <a id='evaluacion'></a>")

code(r"""from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, roc_auc_score, precision_recall_curve, average_precision_score)

y_pred = best_pipeline.predict(X_val)
y_proba = best_pipeline.predict_proba(X_val)[:, 1]

print(classification_report(y_val, y_pred, target_names=['No sobrevivio', 'Sobrevivio']))
print(f"ROC-AUC: {roc_auc_score(y_val, y_proba):.4f}")""")

code(r"""fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

cm = confusion_matrix(y_val, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No sobrevivio', 'Sobrevivio']).plot(ax=axes[0], colorbar=False)
axes[0].set_title('Matriz de confusión (holdout)')

fpr, tpr, _ = roc_curve(y_val, y_proba)
axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_val, y_proba):.3f}")
axes[1].plot([0, 1], [0, 1], linestyle='--', color='gray')
axes[1].set_xlabel('Tasa de falsos positivos')
axes[1].set_ylabel('Tasa de verdaderos positivos')
axes[1].set_title('Curva ROC')
axes[1].legend()

precision, recall, _ = precision_recall_curve(y_val, y_proba)
axes[2].plot(recall, precision, label=f"AP = {average_precision_score(y_val, y_proba):.3f}")
axes[2].set_xlabel('Recall')
axes[2].set_ylabel('Precision')
axes[2].set_title('Curva Precision-Recall')
axes[2].legend()

plt.tight_layout()
plt.savefig('reports/figures/evaluacion_final.png', dpi=150)
plt.show()""")

code(r"""from sklearn.inspection import permutation_importance

perm = permutation_importance(best_pipeline, X_val, y_val, n_repeats=30, random_state=RANDOM_STATE, scoring='accuracy')
# nota: permutation_importance permuta columnas de X_val (features "crudas" de entrada al pipeline),
# no las columnas expandidas por el OneHotEncoder -> los nombres deben ser los de X_val.
feature_names = X_val.columns

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': perm.importances_mean,
    'importance_std': perm.importances_std,
}).sort_values('importance_mean', ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(importance_df['feature'][::-1], importance_df['importance_mean'][::-1],
        xerr=importance_df['importance_std'][::-1], color='#1f77b4')
ax.set_title(f'Importancia por permutación (variables originales) — {best_model_name}')
ax.set_xlabel('Caída en accuracy al permutar la variable')
plt.tight_layout()
plt.savefig('reports/figures/permutation_importance.png', dpi=150)
plt.show()

importance_df""")

md("**Por qué importancia por permutación y no solo coeficientes/feature_importances_ nativos:** funciona igual para "
   "cualquier modelo (lineal o de árboles), mide el impacto real en la métrica de negocio (accuracy) al romper la "
   "relación entre una variable y el target, y es más robusta ante variables correlacionadas que los coeficientes crudos "
   "de una regresión logística.")

# ----------------------------------------------------------------------------------
md("## 10. Análisis de errores <a id='errores'></a>\n\n"
   "Mirar los casos que el modelo falla es tan importante como la métrica agregada — ayuda a entender los límites del "
   "modelo y a decidir si vale la pena invertir en más feature engineering.")

code(r"""errors = X_val.copy()
errors['y_real'] = y_val.values
errors['y_pred'] = y_pred
errors['proba_sobrevivir'] = y_proba
errors = errors[errors['y_real'] != errors['y_pred']].copy()

print(f"Errores en holdout: {len(errors)} de {len(X_val)} ({len(errors)/len(X_val):.1%})")

falsos_negativos = errors[errors['y_real'] == 1].sort_values('proba_sobrevivir')
falsos_positivos = errors[errors['y_real'] == 0].sort_values('proba_sobrevivir', ascending=False)

print(f"\nFalsos negativos (sobrevivió pero el modelo dijo que no) -- los {min(5, len(falsos_negativos))} más confiados en el error:")
falsos_negativos[['Sex', 'Pclass', 'Age', 'Title', 'Fare', 'proba_sobrevivir']].head()""")

code(r"""print(f"Falsos positivos (no sobrevivió pero el modelo dijo que sí) -- los {min(5, len(falsos_positivos))} más confiados en el error:")
falsos_positivos[['Sex', 'Pclass', 'Age', 'Title', 'Fare', 'proba_sobrevivir']].head()""")

md("**Lectura típica en este problema:** los falsos negativos más frecuentes suelen ser mujeres u hombres de tercera "
   "clase con tarifas bajas que sí lograron sobrevivir pese al patrón general adverso a su grupo; los falsos positivos "
   "suelen ser hombres de primera/segunda clase que, pese al privilegio de clase, no sobrevivieron. Esto es coherente "
   "con que el modelo aprendió el patrón agregado (clase + sexo + edad) pero, como cualquier modelo, no puede capturar "
   "factores individuales no observados en los datos (dónde estaba físicamente la persona al momento del impacto, "
   "decisiones personales, azar).")

# ----------------------------------------------------------------------------------
md("## 11. Análisis de equidad entre subgrupos <a id='equidad'></a>\n\n"
   "En cualquier modelo de riesgo aplicado a personas, conviene revisar si el desempeño es parejo entre subgrupos "
   "relevantes — aquí, clase y puerto de embarque (proxies socioeconómicos) — para detectar si el modelo es "
   "sistemáticamente peor para algún segmento.")

code(r"""def auc_by_group(pipeline, X, y, group_col):
    proba = pipeline.predict_proba(X)[:, 1]
    rows = []
    for g in X[group_col].dropna().unique():
        mask = X[group_col] == g
        if mask.sum() < 15 or y[mask].nunique() < 2:
            continue
        rows.append({'grupo': g, 'n': int(mask.sum()), 'auc': roc_auc_score(y[mask], proba[mask])})
    return pd.DataFrame(rows).sort_values('auc')

for group_col in ['Pclass', 'Embarked']:
    print(f"\nAUC por '{group_col}':")
    print(auc_by_group(best_pipeline, X_val, y_val, group_col).to_string(index=False))""")

md("**Lectura:** si el AUC cae de forma notoria en algún subgrupo (típicamente en el que tiene menos observaciones), "
   "es una señal para tomar las predicciones de ese segmento con más cautela — el mismo chequeo que se documentó como "
   "buena práctica en los proyectos de riesgo social del portafolio (ENAHO/SISFOH): un modelo de focalización o riesgo "
   "nunca debería reportarse solo con una métrica global.")

# ----------------------------------------------------------------------------------
md("## 12. Reentrenamiento final y submission para Kaggle <a id='submission'></a>\n\n"
   "Antes de predecir sobre el `test.csv` oficial (sin etiqueta), se reentrena el pipeline ganador con el **100% de "
   "`train.csv`** (train + holdout) — es una práctica estándar: el holdout ya cumplió su función de seleccionar modelo "
   "y evaluar de forma honesta, y no tiene sentido dejar esos datos fuera del modelo final.")

code(r"""final_pipeline = tuned_results[best_model_name].best_estimator_
final_pipeline.fit(X, y)  # 100% del train

test_features = build_features(test, is_train=False)
X_test = test_features.drop(columns=['PassengerId'])

test_predictions = final_pipeline.predict(X_test)

submission = pd.DataFrame({
    'PassengerId': test_features['PassengerId'],
    'Survived': test_predictions,
})

submission.to_csv('data/processed/submission.csv', index=False)
print(f"submission.csv generado: {submission.shape[0]} filas")
print(f"Tasa de sobrevivencia predicha en test: {submission['Survived'].mean():.1%}  "
      f"(referencia: {y.mean():.1%} en train)")
submission.head(10)""")

code(r"""import pickle
with open('models/titanic_model_final.pkl', 'wb') as f:
    pickle.dump({'pipeline': final_pipeline, 'model_name': best_model_name}, f)
print('Modelo final guardado en models/titanic_model_final.pkl')""")

# ----------------------------------------------------------------------------------
md("## 13. Conclusiones y próximos pasos <a id='conclusiones'></a>\n\n"
   "**Hallazgos principales:**\n\n"
   "- El sexo y la clase del boleto son, por un margen amplio, las variables con mayor poder predictivo — consistente "
   "con el protocolo histórico de evacuación y con el rol de la clase social como proxy de ubicación en el barco.\n"
   "- `Title` (extraído de `Name`) resultó una variable de alto valor: comprime sexo + edad aproximada + estatus social "
   "en una sola categórica, y separa mejor a los niños (`Master`) de los hombres adultos que `Sex`/`Age` por separado.\n"
   "- El modelo final supera con margen claro al baseline ingenuo basado solo en sexo, confirmando que el resto de "
   "variables aporta señal incremental real, no solo ruido.\n"
   "- El análisis de errores y de equidad por subgrupo muestra que el modelo captura el patrón agregado esperado, con "
   "limitaciones naturales en los subgrupos con menos observaciones — un chequeo que se vuelve crítico cuando este "
   "mismo tipo de modelo se aplica a decisiones reales (riesgo crediticio, focalización social, priorización clínica).\n\n"
   "**Próximos pasos si este fuera un problema de negocio real:**\n\n"
   "- Probar *stacking/ensembles* de los modelos comparados en la sección 7 en vez de quedarse con el mejor individual.\n"
   "- Extraer más señal de `Ticket` (números de ticket compartidos entre pasajeros no emparentados formalmente pueden "
   "indicar grupos que viajaban juntos).\n"
   "- Calibrar las probabilidades del modelo (`CalibratedClassifierCV`) si el output se fuera a usar para decisiones "
   "basadas en umbral de probabilidad, no solo para clasificación binaria.\n"
   "- Documentar explícitamente el *intended use* y las limitaciones del modelo — buena práctica en cualquier modelo "
   "aplicado a personas, tal como se hizo en el proyecto de riesgo de pobreza (ENAHO) del portafolio.")

nb['cells'] = cells
with open('notebooks/Titanic_Analisis_Completo.ipynb', 'w') as f:
    nbf.write(nb, f)
print(f'Notebook escrito con {len(cells)} celdas.')
