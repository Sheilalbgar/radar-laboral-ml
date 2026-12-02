# Memoria · Radar Laboral

*Detectar a tiempo el riesgo de faltar al trabajo por salud, para ofrecer apoyo antes de la baja.*

**Sheila Albarrán García** · Proyecto de Machine Learning · Bootcamp de Data Science & IA

---

## 1. El problema de negocio

Las bajas por enfermedad cuestan cada año miles de millones de euros a empresas, mutuas y aseguradoras, y las empresas suelen enterarse cuando la baja ya ha empezado. En mi EDA *Radiografía Laboral* vi que **1 de cada 4 trabajadores falta por salud en un año** y que un grupo pequeño, con problemas de **salud física** y **salud mental**, acumula la mayoría de los días.

**Pregunta:** ¿se puede saber antes quién tiene más riesgo de faltar, para ofrecerle apoyo a tiempo?

**Usuario del modelo:** un servicio de prevención de riesgos laborales, una mutua o un departamento de personas, a partir de un cuestionario de salud laboral voluntario.

**Objetivo de negocio:** concentrar las intervenciones preventivas (ergonomía, adaptación del puesto, apoyo psicológico) en quien más las necesita, para reducir días de ausencia con menos coste que intervenir a toda la plantilla.

## 2. Datos

| | |
|---|---|
| **Fuente** | Encuesta de Salud de España 2023, Ministerio de Sanidad (microdatos públicos y anónimos) |
| **Tablas unidas** | Adultos (respuestas de cada persona) + Hogar (situación laboral), por hogar y número de persona |
| **Registros** | 9.794 personas ocupadas (7.835 train / 1.959 test) |
| **Variables** | 41 features en cuatro bloques (persona, trabajo, salud, hábitos y apoyo) + 3 targets |
| **Target principal** | `ausencia`: ¿ha faltado al trabajo por un problema de salud en el último año? (26 % sí) |
| **Target extra** | `baja_larga`: ¿30 días o más? (7 % sí) |

**Fuga de datos evitada:** dejé fuera visitas al médico, ingresos y medicamentos, porque suelen ser consecuencia de la baja y no algo que la empresa sepa antes.

## 3. Metodología

Sigo los pasos de la *ML Guide* de clase. El test se separa **antes de explorar** y no se toca hasta el final.

1. **Fuentes** (`01_Fuentes`): carga, unión de tablas, recodificación, targets y separación train/test estratificada (80/20).
2. **Limpieza y EDA** (`02_LimpiezaEDA`), solo con train:
   - Análisis univariante y bivariante con contrastes estadísticos: chi-cuadrado y V de Cramér para categóricas, U de Mann-Whitney para ordinales y numéricas, correlación de Spearman.
   - Duplicados, missings, anomalías (por ejemplo, más de 16 horas sentado al día) y outliers (rango intercuartílico).
   - Feature engineering: logaritmo de `horas_sentado`, One-Hot de las categóricas, escalado y tres variables nuevas (`salud_fisica`, `salud_mental`, `n_problemas`).
   - Selección de features con cinco técnicas (visual, ANOVA, Mutual Information, SelectFromModel con Random Forest y RFE), hard voting y PCA.
3. **Entrenamiento y evaluación** (`03_Entrenamiento_Evaluacion`):
   - Baseline ("nadie falta"): balanced accuracy 0,50.
   - 8 modelos supervisados en **Pipelines** (el preprocesado se aprende solo con el train de cada pliegue), comparados con validación cruzada estratificada de 5 pliegues.
   - **GridSearchCV** para los 4 mejores: regresión logística (L1 y L2), SVM, LightGBM y CatBoost.
   - Umbral elegido con validación cruzada en train para detectar al menos al 70 % de los casos.
   - Evaluación en test, intervalos de confianza, análisis de errores, interpretación e impacto en negocio.
   - **No supervisado:** K-Means con codo y silhouette, y PCA para visualizar.
4. **Modelo extra** (`04_Modelo_baja_larga`): el mismo proceso para las bajas de 30 días o más.

**Métrica:** `balanced_accuracy` para comparar modelos, porque el accuracy engaña con clases desbalanceadas (un modelo que diga "nadie falta" tiene un 74 % de accuracy). Para el negocio, **recall de la clase 1**: es peor no ofrecer apoyo a quien lo necesita que ofrecérselo a quien no.

## 4. Modelos probados

Validación cruzada (5 pliegues) con todas las features:

| Modelo | Balanced accuracy (CV) |
|---|---|
| CatBoost | 0,727 |
| LightGBM | 0,724 |
| SVM | 0,722 |
| **Regresión logística** | **0,721** |
| Random Forest | 0,712 |
| XGBoost | 0,698 |
| Árbol de decisión | 0,692 |
| KNN | 0,603 |

**Modelo elegido: regresión logística con regularización L1 (C = 0,02).** CatBoost y LightGBM quedaron menos de 1 punto por encima, una diferencia menor que la variación entre pliegues (± 0,013). Con métricas similares elijo el más sencillo, y además es **explicable**: con datos de salud y decisiones sobre personas, hay que poder justificar cada alerta. La L1 usa solo **29 de las 94 columnas**.

## 5. Resultados en test

| Métrica | Test | IC 95 % (bootstrap) |
|---|---|---|
| Recall clase 1 | 0,694 | 0,654 – 0,735 |
| Precisión clase 1 | 0,495 | 0,458 – 0,532 |
| Balanced accuracy | 0,723 | 0,700 – 0,746 |
| ROC AUC | 0,785 | 0,762 – 0,809 |

- Revisando a **1 de cada 3 trabajadores** (36 %), el modelo detecta a **7 de cada 10** que van a faltar.
- De cada 2 marcados, 1 falta de verdad: **el doble que al azar** (26 %). El test binomial da un **p-valor < 0,001**: la mejora sobre el azar es real.
- Balanced accuracy de 0,721 en validación cruzada y 0,723 en test: **no hay sobreajuste**.

**Variables que más pesan** (odds ratio): la **limitación** para hacer las actividades de siempre, la **salud percibida**, la **enfermedad crónica** y el **dolor que interfiere** aumentan el riesgo; el **bienestar** y la **satisfacción con el trabajo** lo reducen. Lo que más predice faltar no es el diagnóstico, sino **cuánto afecta la salud a lo que la persona hace cada día**.

**Análisis de errores:** al modelo se le escapan sobre todo ausencias cortas y agudas (mediana de 5 días), que no se pueden prever con un cuestionario de salud. Los falsos positivos son personas con problemas de salud que no faltaron (presentismo): ofrecerles apoyo también tiene sentido.

**Correlación no es causalidad:** el modelo encuentra asociaciones. Por ejemplo, los funcionarios faltan más que los autónomos, pero no porque estén peor de salud, sino porque a un autónomo le cuesta más cogerse una baja.

## 6. Perfiles de trabajadores (no supervisado)

K-Means (k = 3, elegido con el método del codo y el silhouette score) agrupa a los trabajadores sin ver el target:

| Perfil | % plantilla | % que falta | % baja larga |
|---|---|---|---|
| 1. Sin problemas de salud | 66 % | 16 % | 2,5 % |
| 2. Salud física | 25 % | 42 % | 14 % |
| 3. Salud física + salud mental | 9 % | 60 % | 24 % |

El tercer perfil es solo el 9 % de la plantilla y acumula **un tercio de todos los días** de ausencia. El modelo dice **a quién** atender; el perfil dice **qué** ofrecerle.

## 7. Modelo extra: baja larga (30 días o más)

Regresión logística L1 (C = 0,01) con 12 columnas. En test: recall 0,74, precisión 0,27, ROC AUC 0,85. Revisando a **1 de cada 5** trabajadores detecta a **3 de cada 4** bajas largas, **3,5 veces mejor que al azar** (7,7 %).

## 8. Impacto en negocio

Estimación para **1.000 trabajadores** con supuestos explícitos: 150 € por día de ausencia, 120 € por intervención y una intervención que evita el 20 % de los días de quien la necesita.

| Estrategia | Personas intervenidas | Coste | Ahorro neto | ROI |
|---|---|---|---|---|
| **Con el modelo** | 364 | 43.675 € | **225.590 €** | **5,2** |
| Intervenir a todos | 1.000 | 120.000 € | 194.395 € | 1,6 |

Con el modelo se ahorra más gastando un tercio. El análisis de sensibilidad muestra que compensa en cuanto la intervención evite al menos el **3,2 %** de los días.

## 9. Demo en Streamlit

La app (`app_streamlit/app.py`) recoge un cuestionario de salud laboral y devuelve:

- el riesgo de ausencia (0 a 100) y si supera el umbral de alerta,
- el riesgo de baja larga,
- el perfil de la persona (K-Means),
- las acciones preventivas recomendadas.

No guarda ningún dato: los datos de salud son categoría especial en el RGPD.

## 10. Limitaciones

- La encuesta es **autodeclarada**, y la salud y la ausencia se preguntan sobre el mismo año: el modelo detecta **perfiles de riesgo**, no predice el futuro en sentido estricto.
- No se pueden prever ausencias cortas y agudas (gripes, accidentes).
- No hay datos del puesto concreto (carga física medida, turnos reales, clima laboral).
- El ROI depende de supuestos que hay que validar con datos reales.

## 11. Escalabilidad y próximos pasos

- **Piloto** con una empresa o mutua para medir la eficacia real de las intervenciones y recalcular el ROI.
- Validar con el **historial real de bajas** y reentrenar con datos propios.
- Añadir las ediciones de 2017 y 2020 de la encuesta para tener más casos.
- Probar CatBoost con explicaciones SHAP.
- **Implementación:** el modelo es un pipeline de scikit-learn ligero; se integra en un portal de salud laboral o se sirve como API. El coste principal no es técnico, sino la intervención preventiva.

## 12. Uso responsable

Solo tiene sentido para **ofrecer apoyo voluntario y confidencial**, gestionado por el servicio de salud laboral, y **nunca** para seleccionar, sancionar o despedir.
