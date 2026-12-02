# Diccionario de variables

Todas salen de la **Encuesta de Salud de España 2023** (archivo de adultos, unido con el de hogar para saber quién trabaja). Entre paréntesis, la pregunta original.

## Targets

| Variable | Qué es | Valores |
|---|---|---|
| `ausencia` | Faltó al trabajo por problemas de salud en los últimos 12 meses (E1) | 1 sí, 0 no |
| `baja_larga` | Faltó 30 días o más (a partir de E2) | 1 sí, 0 no |
| `dias_ausencia` | Días que faltó (E2). No se usa para predecir | 0 a 365 |

## Persona

| Variable | Qué es | Valores |
|---|---|---|
| `sexo` | Sexo (SEXOa) | Hombre, Mujer |
| `edad` | Edad (EDADa) | años |
| `ccaa` | Comunidad autónoma (CCAA) | nombre |
| `nivel_estudios` | Nivel de estudios (NIVEST) | 2 no sabe leer ... 9 universidad |
| `vive_en_pareja` | Convive con cónyuge o pareja (A4) | 1 sí, 0 no |
| `nacido_espana` | Nacido en España (A1a) | 1 sí, 0 no |
| `clase_social` | Clase social según la ocupación (CLASE_PR) | 1 directivos ... 6 no cualificados |

## Trabajo

| Variable | Qué es | Valores |
|---|---|---|
| `tipo_contrato` | Tipo de contrato (B8) | Funcionario, Indefinido, Temporal, Sin contrato, Autonomo, Otro |
| `jornada_parcial` | Trabaja a tiempo parcial (B11) | 1 sí, 0 no |
| `tipo_jornada` | Tipo de jornada (B12) | Partida, Mañana, Tarde, Noche, Reducida, Turnos, Irregular, Otra |
| `personas_a_cargo` | Personas a su cargo (B10) | 1 ninguna ... 5 más de 20 |
| `grupo_ocupacion` | Gran grupo de ocupación CNO-11 (B14a_2, primera cifra) | Directivos, Profesionales cientificos, ... |
| `sector` | Sector de actividad CNAE-09 (B13a_2, dos primeras cifras) | Agricultura, Industria, ... |
| `esfuerzo_fisico` | Actividad física en el trabajo (O1) | 1 sentado, 2 de pie, 3 caminando con peso, 4 gran esfuerzo |
| `estres_trabajo` | Estrés en el trabajo (H3) | 1 nada ... 7 mucho |
| `satisfaccion_trabajo` | Satisfacción con el trabajo (H4) | 1 nada ... 7 mucha |

## Salud

| Variable | Qué es | Valores |
|---|---|---|
| `salud_percibida` | Estado de salud en los últimos 12 meses (C1) | 1 muy bueno ... 5 muy malo |
| `enfermedad_cronica` | Enfermedad o problema crónico (C2) | 1 sí, 0 no |
| `limitacion` | Limitación por un problema de salud en los últimos 6 meses (C3a) | 0 nada, 1 algo, 2 grave |
| `dolor` | Dolor en las últimas 4 semanas (G7) | 1 ninguno ... 6 extremo |
| `dolor_interfiere` | Cuánto dificultó el dolor sus actividades (G8) | 1 nada ... 5 mucho |
| `dificultad_concentrarse` | Dificultad para concentrarse (F8) | 1 ninguna ... 4 no puede |
| `lumbar`, `cervical`, `artrosis`, `depresion`, `ansiedad_cronica`, `otros_mentales`, `migrana`, `tension_alta`, `alergia`, `asma`, `lesion_accidente` | Lo ha padecido en los últimos 12 meses (C5b). Nombres oficiales: «Dolor de espalda crónico (lumbar)», «Dolor de espalda crónico (cervical)», «Artrosis (excluyendo artritis)», «Depresión», «Ansiedad crónica», «Otros problemas mentales», «Migraña o dolor de cabeza frecuente», «Tensión alta», «Alergia crónica», «Asma (incluida asma alérgica)», «Lesiones o defectos permanentes causados por un accidente» | 1 sí, 0 no |
| `severidad_depresiva` | Síntomas depresivos, PHQ-8 (SEVERIDAD_DEPRESIVA) | 1 ninguna ... 5 grave |
| `bienestar` | Índice de bienestar (INDICE_BIENESTAR) | 0 a 100 |

## Hábitos y apoyo

| Variable | Qué es | Valores |
|---|---|---|
| `imc` | Índice de masa corporal (IMC) | 1 bajo peso, 2 normal, 3 sobrepeso, 4 obesidad |
| `actividad_fisica` | Actividad física en el tiempo libre (O2) | 1 ninguna ... 4 entrena varias veces por semana |
| `horas_sentado` | Horas sentado en un día normal (O10_1) | horas |
| `fuma` | Fuma (Q1) | 1 sí, 0 no |
| `apoyo_social` | Con cuántas personas puede contar si tiene un problema grave (S1) | 1 ninguna ... 4 más de 5 |
| `cuida_a_alguien` | Cuida al menos una vez por semana de alguien mayor o enfermo (T1) | 1 sí, 0 no |

Los códigos de "No sabe / No contesta" (8, 9 o 99) se dejan vacíos y se rellenan dentro del modelo con la mediana o la categoría más frecuente del train.

## Variables nuevas (Feature Engineering, notebook 03)

| Variable | Cómo se calcula | Valores |
|---|---|---|
| `salud_fisica` | 1 si tiene «Dolor de espalda crónico (lumbar)», «Dolor de espalda crónico (cervical)» o «Artrosis (excluyendo artritis)». No son todas las enfermedades físicas, solo estas tres, igual que en el EDA | 1 sí, 0 no |
| `salud_mental` | 1 si tiene «Depresión» o «Ansiedad crónica» | 1 sí, 0 no |
| `n_problemas` | Número de los 11 problemas de salud que ha tenido en el último año | 0 a 11 |

**Limpieza:** `horas_sentado` mayor de 16 se considera error de respuesta y se deja vacío (función `preparar` en `funciones.py`).
