# Radar Laboral

*Ver antes para actuar antes: detectar a tiempo el riesgo de faltar al trabajo por salud, para ofrecer apoyo antes de la baja.*

Proyecto de Machine Learning que continúa mi EDA **[Radiografía Laboral](https://github.com/Sheilalbgar/radiografia-laboral-eda)**. La **radiografía** mostró cómo es el absentismo por salud en España; el **radar** busca detectarlo antes de que llegue.

> **¿Por dónde empiezo?** Por la **[memoria](docs/memoria.md)** (resumen del proyecto) o por **[`notebooks/05_Resumen_resultados.ipynb`](notebooks/05_Resumen_resultados.ipynb)** (la versión limpia con los resultados). El proceso completo, paso a paso, está en [`notebooks`](notebooks) (01 a 04). Las presentaciones están en [`docs`](docs).

![App Radar Laboral](docs/img/app_radar_laboral.png)

**[Ver vídeo de la demo de la app (1 min)](docs/demo_app.mp4)**

## Por qué este proyecto

Elegí este tema porque conozco bien el problema: antes de dedicarme a los datos trabajé **16 años como terapeuta ocupacional en reincorporación laboral**, y sé que cuando una persona llega a la baja, volver es mucho más difícil que si se hubiera actuado antes. Las empresas suelen enterarse cuando la baja ya ha empezado: los datos permiten adelantarse.

En mi EDA encontré que:

- En 2025 empezaron **9,2 millones de bajas** por enfermedad común en España, un 12,8 % más que en 2023.
- **1 de cada 4** trabajadores falta por salud en un año.
- El **1,6 %** se lleva **la mitad** de los días, con un perfil claro: problemas de **salud física** y **salud mental**.

La pregunta de este proyecto es: **¿se puede saber antes quién tiene más riesgo de faltar, para ofrecerle apoyo a tiempo?**

## Resultados

Con datos reales de **9.794 trabajadores** he construido:

| | Qué hace | Modelo | Resultado en test |
|---|---|---|---|
| **Riesgo de ausencia** | ¿Faltará por salud en un año? (26 %) | Regresión logística L1 (29 de 94 columnas) | Revisando a **1 de cada 3** trabajadores detecta a **7 de cada 10** que faltarán. De cada 2 marcados, 1 falta de verdad: **el doble que al azar** |
| **Riesgo de baja larga** | ¿Faltará 30 días o más? (7 %) | Regresión logística L1 (12 columnas) | Revisando a **1 de cada 5** detecta a **3 de cada 4** bajas largas: **3,5 veces mejor que al azar** |
| **Perfiles** (no supervisado) | Agrupa a los trabajadores sin ver el target | K-Means + PCA | 3 perfiles. El de **salud física + salud mental** es el 9 % de la plantilla y acumula **un tercio de todos los días** de ausencia |

Y una **app en Streamlit** que, a partir de un cuestionario, da los dos riesgos, el perfil y **qué tipo de apoyo** tendría sentido. No guarda ningún dato.

**¿Me puedo fiar de estas cifras?** Intervalos de confianza del 95 % (bootstrap con 1.000 repeticiones sobre el test):

| Métrica | Test | IC 95 % |
|---|---|---|
| Recall clase 1 | 0,694 | 0,654 – 0,735 |
| Precisión clase 1 | 0,495 | 0,458 – 0,532 |
| Balanced accuracy | 0,723 | 0,700 – 0,746 |
| ROC AUC | 0,785 | 0,762 – 0,809 |

Un **test binomial** confirma que la precisión del modelo (49,5 %) es significativamente mayor que la del azar (26 %): **p-valor < 0,001**.

## Impacto en negocio

Estimación para una plantilla de **1.000 trabajadores**, con supuestos explícitos (150 € por día de ausencia, 120 € por intervención, la intervención evita el 20 % de los días):

| Estrategia | Personas intervenidas | Coste | Ahorro neto | ROI |
|---|---|---|---|---|
| **Con el modelo** | 364 | 43.675 € | **225.590 €** | **5,2** |
| Intervenir a todos | 1.000 | 120.000 € | 194.395 € | 1,6 |

Con el modelo se interviene a **1 de cada 3** trabajadores y se ahorra más que interviniendo a todos. Compensa en cuanto la intervención evite al menos el **3,2 %** de los días. Los supuestos se pueden cambiar en el notebook 03; el siguiente paso sería medir la eficacia real con un piloto.

## Lo que más pesa

![Odds ratio del modelo de ausencia](docs/img/odds_ratio.png)

- Lo que más predice faltar es la **limitación**: cuánto le impide a la persona un problema de salud hacer sus actividades de siempre.
- Le siguen la **salud percibida**, la **enfermedad crónica** y el **dolor que interfiere** en el día a día. Más **bienestar** y más **satisfacción con el trabajo** reducen el riesgo.

**Conclusión para negocio:** lo que más predice faltar no es el diagnóstico, sino **cuánto afecta la salud a lo que la persona hace cada día**. Y eso se puede trabajar con adaptaciones del puesto y apoyo.

## Perfiles de trabajadores

![Perfiles con PCA](docs/img/perfiles_pca.png)

| Perfil | % plantilla | % que falta | % baja larga | Intervención |
|---|---|---|---|---|
| 1. Sin problemas de salud | 66 % | 16 % | 2,5 % | Promoción de la salud general |
| 2. Salud física | 25 % | 42 % | 14 % | Ergonomía, adaptación del puesto, manejo del dolor |
| 3. Salud física + salud mental | 9 % | 60 % | 24 % | Abordaje combinado y prioritario, plan de vuelta al trabajo |

**Salud física** = «Dolor de espalda crónico (lumbar)», «Dolor de espalda crónico (cervical)» o «Artrosis (excluyendo artritis)». **Salud mental** = «Depresión» o «Ansiedad crónica». Uso los nombres de la encuesta, igual que en el EDA.

## Qué demuestra este proyecto

| Área | Qué he hecho |
|---|---|
| **Planteamiento** | Traducir una necesidad de negocio a un problema de clasificación y elegir la métrica según el coste de cada error |
| **Datos** | Microdatos reales con más de 400 columnas: selección de variables, recodificación y control de la fuga de datos |
| **Modelado** | Pipelines de scikit-learn, 8 algoritmos comparados con validación cruzada, GridSearchCV, regularización L1 y ajuste del umbral |
| **Evaluación** | Análisis de errores, sobreajuste, intervalos de confianza (bootstrap), test de significancia e interpretación con odds ratio |
| **Negocio** | Estimación del ahorro y del ROI con supuestos explícitos y análisis de sensibilidad |
| **No supervisado** | Segmentación con K-Means y visualización con PCA |
| **Producto** | App en Streamlit que convierte el modelo en una herramienta usable, sin guardar datos sensibles |
| **Comunicación** | Resultados explicados para alguien sin perfil técnico, con limitaciones y uso responsable |

## Datos

**Encuesta de Salud de España 2023** ([Ministerio de Sanidad](https://www.sanidad.gob.es/estadisticas/microdatos.do)): microdatos reales y anónimos, una fila por persona.

- **9.794 ocupados** y **41 variables** de cuatro bloques: persona, trabajo, salud y hábitos/apoyo. Unos **430.000 datos**.
- Dejo fuera, a propósito, las visitas al médico, los ingresos y los medicamentos: suelen ser **consecuencia** de la baja y el modelo haría trampas (*data leakage*).

## Cómo lo he hecho

Sigo los pasos de un proyecto de ML de principio a fin, con la estructura que pide el enunciado:

1. **Fuentes** (`01_Fuentes`): carga de las dos tablas de la encuesta (adultos y hogar), unión por hogar y persona, selección de variables sin fuga de datos, targets, métrica y separación **train/test (80/20) antes de explorar**.
2. **Limpieza y EDA** (`02_LimpiezaEDA`), solo con train:
   - MiniEDA: univariante, bivariante con **contrastes estadísticos** (chi-cuadrado y V de Cramér, U de Mann-Whitney, Spearman, p-valores), duplicados, missings, anomalías y outliers.
   - Feature engineering: logaritmo, One-Hot, escalado y tres features nuevas (`salud_fisica`, `salud_mental`, `n_problemas`).
   - Selección con 5 técnicas (visual, ANOVA, Mutual Information, SelectFromModel, RFE), hard voting y PCA.
3. **Entrenamiento y evaluación** (`03_Entrenamiento_Evaluacion`):
   - Baseline y **8 modelos supervisados** (regresión logística, KNN, SVM, árbol, Random Forest, XGBoost, LightGBM, CatBoost) en **Pipelines**, con `cross_val_score` (k = 5) y **GridSearchCV**.
   - **Regla de la sencillez**, umbral elegido en train, evaluación en test con **intervalos de confianza del 95 % (bootstrap)** y **test binomial** frente al azar.
   - Análisis de errores, interpretación con odds ratio e **impacto en negocio (ROI)**.
   - **No supervisado**: K-Means (codo y silhouette) y PCA para encontrar perfiles de trabajadores.
4. **Modelo extra de baja larga** (`04_Modelo_baja_larga`): el mismo proceso para el caso más costoso.

**Métrica:** `balanced_accuracy` (recall medio) para comparar modelos, porque el accuracy engaña con clases desbalanceadas, y **recall de la clase 1** para el negocio: es peor no ofrecer apoyo a quien lo necesita que ofrecérselo a quien no.

**¿Por qué no el modelo con más nota?** CatBoost y LightGBM quedaron **1 punto** por encima, menos que la variación entre pliegues. Elegí la regresión logística L1 porque es más sencilla y **explicable**: con datos de salud y decisiones sobre personas, la empresa tiene que poder explicar cada alerta.

## Estructura

```
radar-laboral-ml/
├── README.md
├── LICENSE
├── requirements.txt                       librerías para todo el proyecto
├── .gitignore
├── .streamlit/config.toml                 colores de la app
├── data/
│   ├── raw/                               microdatos y diseño de registro de la encuesta (originales)
│   ├── processed/                         ocupados_ml.csv (datos procesados) y listas_features.json
│   ├── train/                             train.csv
│   └── test/                              test.csv
├── notebooks/
│   ├── 01_Fuentes.ipynb                   adquisición y unión de fuentes, problema, train/test
│   ├── 02_LimpiezaEDA.ipynb               limpieza, EDA, feature engineering y selección
│   ├── 03_Entrenamiento_Evaluacion.ipynb  8 modelos supervisados + K-Means, evaluación, negocio
│   ├── 04_Modelo_baja_larga.ipynb         modelo extra: baja de 30 días o más
│   └── 05_Resumen_resultados.ipynb        versión limpia con los resultados
├── src/
│   ├── data_processing.py                 data/raw -> data/processed
│   ├── training.py                        data/processed -> data/train, data/test y models/final_model.pkl
│   ├── evaluation.py                      evalúa final_model.pkl con data/test (métricas e intervalos)
│   ├── funciones.py                       limpieza, features nuevas y preprocesador
│   └── bootcampviztools.py                funciones de gráficos de clase
├── models/
│   ├── final_model.pkl                    modelo final (regresión logística L1 + umbral)
│   ├── trained_model_1.pkl ... _8.pkl     los 8 modelos supervisados entrenados
│   ├── trained_model_baja_larga.pkl       modelo extra de baja larga
│   └── trained_model_kmeans.pkl           perfiles (K-Means)
├── app_streamlit/
│   ├── app.py                             la app de Streamlit
│   └── requirements.txt                   librerías para la app
└── docs/
    ├── negocio.pptx                       presentación de negocio
    ├── ds.pptx                            presentación técnica (data science)
    ├── memoria.md                         memoria del proyecto
    ├── diccionario_variables.md           qué significa cada variable
    ├── metricas_test.csv                  métricas del modelo final con intervalos de confianza
    ├── demo_app.mp4                       vídeo de la demo de la app (1 min)
    └── img/                               gráficos
```

**Los modelos guardados:**

| Archivo | Modelo |
|---|---|
| `final_model.pkl` | **Modelo final**: regresión logística L1 (C = 0,02) + umbral 0,465 |
| `trained_model_1.pkl` | Regresión logística (mejor del GridSearchCV) |
| `trained_model_2.pkl` | KNN |
| `trained_model_3.pkl` | SVM (mejor del GridSearchCV) |
| `trained_model_4.pkl` | Árbol de decisión |
| `trained_model_5.pkl` | Random Forest |
| `trained_model_6.pkl` | XGBoost |
| `trained_model_7.pkl` | LightGBM (mejor del GridSearchCV) |
| `trained_model_8.pkl` | CatBoost (mejor del GridSearchCV) |
| `trained_model_baja_larga.pkl` | Modelo extra de baja larga (regresión logística L1) |
| `trained_model_kmeans.pkl` | Perfiles de trabajadores (K-Means, no supervisado) |

## Cómo ejecutarlo

Con un **entorno virtual**, para no mezclar librerías con otros proyectos. Probado con **Python 3.13**; `requirements.txt` fija las versiones exactas, porque los modelos guardados necesitan la misma versión de scikit-learn (1.9.1). Desde la carpeta del proyecto:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (en Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Opción 1. Con los scripts** (rápido, desde la carpeta principal):

```bash
python src/data_processing.py      # data/raw -> data/processed
python src/training.py             # train/test y models/final_model.pkl
python src/evaluation.py           # métricas en test con intervalos de confianza
```

**Opción 2. Con los notebooks**: ejecútalos en orden (01 → 04). El 03 guarda los 8 `trained_model_n.pkl`, `final_model.pkl` y el K-Means.

**La app:**

```bash
streamlit run app_streamlit/app.py
```

Si no puedes ejecutarla, en [`docs/demo_app.mp4`](docs/demo_app.mp4) hay un vídeo de 1 minuto con la demo.

## Uso responsable

Los datos de salud son **categoría especial** en el RGPD. Una herramienta así solo tiene sentido para **ofrecer apoyo voluntario y confidencial**, gestionada por el servicio de salud laboral, y **nunca** para seleccionar, sancionar o despedir. La app **no guarda** lo que se escribe. El modelo encuentra **asociaciones, no causas**.

## Limitaciones

- La encuesta es **autodeclarada** y la salud y la ausencia se preguntan sobre el mismo año: el modelo detecta **perfiles de riesgo**, no predice el futuro en sentido estricto.
- Las ausencias cortas y agudas (una gripe) no se pueden prever con estos datos: son la mayoría de los errores del modelo.
- No hay datos del puesto concreto (carga física medida, turnos reales, clima laboral).

## Próximos pasos

- Validarlo con el historial real de bajas de una empresa o mutua.
- Añadir las ediciones de 2017 y 2020 de la encuesta para tener más casos.
- Probar CatBoost con explicaciones SHAP.

## Tecnologías

Python · pandas · NumPy · Matplotlib · Seaborn · SciPy · scikit-learn · XGBoost · LightGBM · CatBoost · Streamlit · Jupyter

## In short (English)

**Radar Laboral** is a Machine Learning project that flags workers at higher risk of missing work for health reasons, so that support can be offered before a sick leave starts. It continues the EDA [Radiografía Laboral](https://github.com/Sheilalbgar/radiografia-laboral-eda).

- **Data:** 2023 Spanish Health Survey microdata, 9,794 employed people and 41 variables, excluding variables that would leak the target.
- **Modelling:** 8 supervised models compared with scikit-learn pipelines, 5-fold cross-validation and GridSearchCV. The final model is an **L1 logistic regression**: simpler and explainable, and within one point of CatBoost and LightGBM.
- **Test results:** recall **0.69** (95% CI 0.65–0.74), precision **0.50** versus 0.26 by chance (binomial test p < 0.001), ROC AUC **0.79**. Reviewing 1 in 3 workers finds 7 in 10 of those who will be absent.
- **Extra:** a model for long leaves (30+ days) and a K-Means + PCA segmentation into 3 profiles. The physical + mental health profile is 9% of the workforce and accounts for a third of all days of absence.
- **Business case** for 1,000 workers, with explicit assumptions: ROI **5.2** using the model versus 1.6 intervening on everyone.
- **Streamlit app** (1-minute demo in [`docs/demo_app.mp4`](docs/demo_app.mp4)) that stores no data. Health data is a special category under the GDPR, so the tool is meant only for voluntary, confidential support, never for selection or sanctions.

---

**Sheila Albarrán García** · [LinkedIn](https://www.linkedin.com/in/sheila-albarr%C3%A1n-garc%C3%ADa-77a861345/) · [GitHub](https://github.com/Sheilalbgar)
