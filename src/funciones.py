"""Funciones de apoyo de Radar Laboral.

Las uso en varios notebooks, por eso las tengo aquí y no repetidas.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, iqr


# Nombres oficiales de la Encuesta de Salud (los mismos que uso en el EDA)
NOMBRES_ENCUESTA = {
    "lumbar": "Dolor de espalda crónico (lumbar)",
    "cervical": "Dolor de espalda crónico (cervical)",
    "artrosis": "Artrosis (excluyendo artritis)",
    "depresion": "Depresión",
    "ansiedad_cronica": "Ansiedad crónica",
    "otros_mentales": "Otros problemas mentales",
    "migrana": "Migraña o dolor de cabeza frecuente",
    "tension_alta": "Tensión alta",
    "alergia": "Alergia crónica",
    "asma": "Asma (incluida asma alérgica)",
    "lesion_accidente": "Lesiones o defectos permanentes causados por un accidente",
}

# Grupos de salud definidos igual que en el EDA
SALUD_FISICA = ["lumbar", "cervical", "artrosis"]
SALUD_MENTAL = ["depresion", "ansiedad_cronica"]
PROBLEMAS = list(NOMBRES_ENCUESTA.keys())


def data_report(df):
    """Tabla con el tipo, el % de vacíos, los valores únicos y la cardinalidad de cada columna (de la ML Guide)."""
    reporte = pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "missings_%": (df.isna().mean() * 100).round(2),
        "unicos": df.nunique(),
        "cardinalidad_%": (df.nunique() / len(df) * 100).round(2),
    })
    return reporte


def nuevas_features(df):
    """Añade las variables nuevas que creo a partir de las que ya tengo.

    - salud_fisica: 1 si tiene alguno de los 3 problemas físicos de la encuesta (lumbar, cervical o artrosis).
    - salud_mental: 1 si tiene Depresión o Ansiedad crónica.
    - n_problemas: cuántos de los 11 problemas de salud ha tenido en el último año.
    """
    df = df.copy()
    df["salud_fisica"] = df[SALUD_FISICA].max(axis=1)
    df["salud_mental"] = df[SALUD_MENTAL].max(axis=1)
    df["n_problemas"] = df[PROBLEMAS].sum(axis=1)
    return df


def cramers_v(x, y):
    """V de Cramér: fuerza de la relación entre dos variables categóricas (0 = nada, 1 = total)."""
    tabla = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabla)[0]
    n = tabla.values.sum()
    k = min(tabla.shape) - 1
    return np.sqrt(chi2 / (n * k))


def limites_iqr(serie, param=1.5):
    """Límites por debajo y por encima de los cuales un valor es outlier según el rango intercuartílico (ML Guide)."""
    rango = iqr(serie, nan_policy="omit")
    q1 = np.nanpercentile(serie, 25)
    q3 = np.nanpercentile(serie, 75)
    return q1 - rango * param, q3 + rango * param


# Variables por tipo (las clasifico en el MiniEDA, notebook 02)
FEATURES_CAT = ["sexo", "ccaa", "tipo_contrato", "tipo_jornada", "grupo_ocupacion", "sector"]
FEATURES_LOG = ["horas_sentado"]   # numérica con cola a la derecha: le aplico logaritmo


def preparar(df):
    """Limpieza y variables nuevas que aplico igual a train, test y a los datos de la app.

    - Más de 16 horas sentado al día no es posible en un día con trabajo y sueño: lo dejo vacío.
    - Añado salud_fisica, salud_mental y n_problemas.
    """
    df = df.copy()
    df.loc[df["horas_sentado"] > 16, "horas_sentado"] = np.nan
    df = nuevas_features(df)
    return df


def crear_preprocesador(features):
    """Prepara las features para los modelos (va dentro del Pipeline, así se aprende solo con train).

    - Categóricas: relleno con la moda y One-Hot Encoding.
    - horas_sentado: relleno con la mediana, logaritmo (log1p) y escalado.
    - Resto (binarias, ordinales y numéricas): relleno con la mediana y escalado.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    cat = [c for c in features if c in FEATURES_CAT]
    log = [c for c in features if c in FEATURES_LOG]
    num = [c for c in features if c not in cat and c not in log]

    transformadores = []
    if num:
        transformadores.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                                 ("scaler", StandardScaler())]), num))
    if log:
        transformadores.append(("log", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                                 ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                                 ("scaler", StandardScaler())]), log))
    if cat:
        transformadores.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(transformadores, verbose_feature_names_out=False)
