# Radar Laboral - detector de riesgo de ausencia laboral por salud
# Para abrirla (con el entorno virtual activado), desde la carpeta del proyecto:
#     streamlit run app_streamlit/app.py
#
# La app NO guarda ningún dato: lo que se escribe en el formulario solo se usa para calcular el resultado
# en ese momento y desaparece al cerrar la página.

import sys
import pickle
import numpy as np
import pandas as pd
import streamlit as st

COLOR_PRINCIPAL = "#00868B"
COLOR_DESTACADO = "#F2937D"
COLOR_SUAVE = "#B8E2DE"

st.set_page_config(page_title="Radar Laboral", layout="wide")

# ---------- 1. Cargo los modelos y mis funciones ----------
# Las rutas son desde la carpeta principal del proyecto (desde ahí se lanza streamlit run)
sys.path.append("src")
from funciones import preparar, NOMBRES_ENCUESTA


@st.cache_resource
def cargar(nombre):
    """Carga un modelo guardado con pickle (solo una vez, gracias a la caché de Streamlit)."""
    with open("models/" + nombre, "rb") as archivo:
        return pickle.load(archivo)


ausencia = cargar("final_model.pkl")
baja_larga = cargar("trained_model_baja_larga.pkl")
perfiles = cargar("trained_model_kmeans.pkl")

# ---------- 2. Cabecera ----------
st.title("Radar Laboral")
st.markdown("**Ver antes para actuar antes: detectar el riesgo de faltar al trabajo por salud "
            "para ofrecer apoyo antes de la baja.**")
st.caption("Modelos entrenados con 7.835 trabajadores de la Encuesta de Salud de España 2023. "
           "Es una herramienta orientativa para priorizar apoyo, no un diagnóstico.")

# ---------- 3. Formulario ----------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Persona")
    sexo = st.radio("Sexo", ["Mujer", "Hombre"], horizontal=True)
    edad = st.slider("Edad", 16, 75, 45)
    ccaa = st.selectbox("Comunidad autónoma", ["Andalucia", "Aragon", "Asturias", "Baleares", "Canarias", "Cantabria",
                                               "Castilla y Leon", "Castilla-La Mancha", "Cataluña", "C. Valenciana",
                                               "Extremadura", "Galicia", "Madrid", "Murcia", "Navarra", "Pais Vasco",
                                               "La Rioja", "Ceuta", "Melilla"], index=12)

    st.subheader("Hábitos y apoyo")
    actividad = st.select_slider("Actividad física en el tiempo libre",
                                 ["Ninguna", "Ocasional", "Varias veces al mes", "Varias veces por semana"],
                                 value="Ocasional")
    horas_sentado = st.slider("Horas sentado en un día normal", 0, 16, 4)
    fuma = st.checkbox("Fuma")
    apoyo = st.select_slider("Personas con las que puede contar si tiene un problema grave",
                             ["Ninguna", "1 o 2", "De 3 a 5", "Más de 5"], value="De 3 a 5")
    cuida = st.checkbox("Cuida de alguien mayor o con una enfermedad crónica")

with col2:
    st.subheader("Trabajo")
    sector = st.selectbox("Sector", ["Agricultura", "Industria", "Construccion", "Comercio", "Transporte", "Hosteleria",
                                     "Servicios a empresas", "Administracion publica", "Educacion",
                                     "Sanidad y servicios sociales", "Otros servicios"], index=9)
    ocupacion = st.selectbox("Ocupación", ["Directivos", "Profesionales cientificos", "Tecnicos de apoyo",
                                           "Administrativos", "Servicios y ventas", "Agricultura cualificados",
                                           "Industria y construccion cualificados", "Operadores de maquinaria",
                                           "Ocupaciones elementales", "Militares"], index=1)
    contrato = st.selectbox("Tipo de contrato", ["Indefinido", "Temporal", "Funcionario", "Autonomo",
                                                 "Sin contrato", "Otro"])
    jornada = st.selectbox("Jornada", ["Partida", "Mañana", "Tarde", "Noche", "Turnos", "Reducida", "Irregular", "Otra"])
    esfuerzo = st.select_slider("Esfuerzo físico en el trabajo",
                                ["Sentado", "De pie", "Caminando con peso", "Gran esfuerzo"], value="De pie")
    estres = st.slider("Estrés en el trabajo (1 nada, 7 mucho)", 1, 7, 5)
    satisfaccion = st.slider("Satisfacción con el trabajo (1 nada, 7 mucha)", 1, 7, 6)

with col3:
    st.subheader("Salud")
    salud = st.select_slider("Salud percibida", ["Muy buena", "Buena", "Regular", "Mala", "Muy mala"], value="Buena")
    limitacion = st.radio("¿Le limita un problema de salud en sus actividades de siempre?",
                          ["Nada", "Algo", "Mucho"], horizontal=True)
    dolor = st.select_slider("Dolor en las últimas 4 semanas",
                             ["Ninguno", "Muy leve", "Leve", "Moderado", "Severo", "Extremo"], value="Ninguno")
    interfiere = st.select_slider("¿Cuánto le ha dificultado el dolor sus actividades?",
                                  ["Nada", "Un poco", "Moderadamente", "Bastante", "Mucho"], value="Nada")
    concentrarse = st.select_slider("Dificultad para concentrarse",
                                    ["Ninguna", "Alguna", "Mucha", "No puede"], value="Ninguna")
    sintomas = st.select_slider("Síntomas depresivos en las últimas 2 semanas",
                                ["Ninguno", "Leves", "Moderados", "Moderadamente graves", "Graves"], value="Ninguno")
    bienestar = st.slider("Bienestar emocional (0 muy bajo, 100 muy alto)", 0, 100, 80)
    cronica = st.checkbox("Tiene alguna enfermedad crónica o de larga duración")

    st.markdown("**Problemas de salud en el último año** (nombres de la Encuesta de Salud)")
    problemas = {}
    for clave, nombre in NOMBRES_ENCUESTA.items():
        problemas[clave] = st.checkbox(nombre)

# ---------- 4. Monto la fila con el mismo formato que el train ----------
fila = pd.DataFrame([{
    "sexo": sexo,
    "edad": edad,
    "ccaa": ccaa,
    "nivel_estudios": np.nan,       # lo que no pregunto queda vacío y el modelo lo rellena con la mediana del train
    "vive_en_pareja": np.nan,
    "nacido_espana": np.nan,
    "clase_social": np.nan,
    "tipo_contrato": contrato,
    "jornada_parcial": 1 if jornada == "Reducida" else 0,
    "tipo_jornada": jornada,
    "personas_a_cargo": np.nan,
    "grupo_ocupacion": ocupacion,
    "sector": sector,
    "esfuerzo_fisico": ["Sentado", "De pie", "Caminando con peso", "Gran esfuerzo"].index(esfuerzo) + 1,
    "estres_trabajo": estres,
    "satisfaccion_trabajo": satisfaccion,
    "salud_percibida": ["Muy buena", "Buena", "Regular", "Mala", "Muy mala"].index(salud) + 1,
    "enfermedad_cronica": int(cronica),
    "limitacion": ["Nada", "Algo", "Mucho"].index(limitacion),
    "dolor": ["Ninguno", "Muy leve", "Leve", "Moderado", "Severo", "Extremo"].index(dolor) + 1,
    "dolor_interfiere": 1 if dolor == "Ninguno" else ["Nada", "Un poco", "Moderadamente", "Bastante", "Mucho"].index(interfiere) + 1,
    "dificultad_concentrarse": ["Ninguna", "Alguna", "Mucha", "No puede"].index(concentrarse) + 1,
    "severidad_depresiva": ["Ninguno", "Leves", "Moderados", "Moderadamente graves", "Graves"].index(sintomas) + 1,
    "bienestar": bienestar,
    "imc": np.nan,
    "actividad_fisica": ["Ninguna", "Ocasional", "Varias veces al mes", "Varias veces por semana"].index(actividad) + 1,
    "horas_sentado": horas_sentado,
    "fuma": int(fuma),
    "apoyo_social": ["Ninguna", "1 o 2", "De 3 a 5", "Más de 5"].index(apoyo) + 1,
    "cuida_a_alguien": int(cuida),
}])
for clave, marcado in problemas.items():
    fila[clave] = int(marcado)

# Misma limpieza y mismas variables nuevas que en los notebooks (salud_fisica, salud_mental, n_problemas)
fila = preparar(fila)

# ---------- 5. Predicción ----------
p_ausencia = ausencia["modelo"].predict_proba(fila[ausencia["features"]])[0, 1]
p_larga = baja_larga["modelo"].predict_proba(fila[baja_larga["features"]])[0, 1]
cluster = perfiles["kmeans"].predict(perfiles["preparacion"].transform(fila[perfiles["variables"]]))[0]
perfil = perfiles["nombres"][cluster]


def mostrar(titulo, puntuacion, umbral, texto_alerta):
    """Muestra la puntuación de riesgo (0-100) y si pasa el umbral de alerta elegido en los notebooks."""
    st.metric(titulo, str(round(puntuacion * 100)) + " / 100",
              "Umbral de alerta: " + str(round(umbral * 100)), delta_color="off")
    if puntuacion >= umbral:
        st.markdown("<span style='color:" + COLOR_DESTACADO + "; font-weight:bold'>" + texto_alerta + "</span>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<span style='color:" + COLOR_PRINCIPAL + "; font-weight:bold'>Sin alerta</span>",
                    unsafe_allow_html=True)


st.divider()
st.header("Resultado")

r1, r2, r3 = st.columns(3)
with r1:
    mostrar("Riesgo de faltar por salud en un año", p_ausencia, ausencia["umbral"], "Alerta: ofrecer apoyo")
with r2:
    mostrar("Riesgo de una baja de 30 días o más", p_larga, baja_larga["umbral"],
            "Alerta: plan de prevención y vuelta al trabajo")
with r3:
    st.metric("Perfil (K-Means)", perfil[3:])
    st.caption("Grupo de trabajadores al que más se parece según su salud, su trabajo y sus hábitos.")

st.caption("La puntuación ordena el riesgo de 0 a 100. No es una probabilidad exacta: el modelo da más peso a "
           "quien falta para no dejar escapar casos. El umbral de alerta está elegido para detectar al menos "
           "al 70 % de las personas que acabarán faltando.")

# ---------- 6. Acciones preventivas recomendadas (orientativas) ----------
st.subheader("Acciones preventivas recomendadas")

por_perfil = {
    "1. Sin problemas de salud": "**Promoción de la salud** general: pausas activas, ergonomía básica y actividad física.",
    "2. Salud física": "**Ergonomía y adaptación del puesto**: valoración del puesto, manejo del dolor, "
                       "ejercicio terapéutico e higiene postural.",
    "3. Salud física + salud mental": "**Abordaje combinado y prioritario**: apoyo psicológico, gestión del estrés, "
                                      "revisión de la carga de trabajo y, si hay baja, plan de vuelta al trabajo gradual.",
}
ideas = [por_perfil[perfil]]
if fila["limitacion"][0] > 0:
    ideas.append("**Adaptación de las tareas** con un plan de actividad graduada.")
if fila["dolor_interfiere"][0] >= 3:
    ideas.append("El dolor interfiere en su día a día: **valoración ergonómica** del puesto.")
if estres >= 6 or satisfaccion <= 3:
    ideas.append("**Revisar carga y organización del trabajo** (estrés alto o satisfacción baja).")
if esfuerzo in ["Caminando con peso", "Gran esfuerzo"]:
    ideas.append("**Revisión de cargas** y formación en manipulación manual.")
if apoyo == "Ninguna" or cuida:
    ideas.append("**Conciliación y apoyo social**: flexibilidad horaria y recursos para quien cuida.")
for idea in ideas:
    st.markdown("- " + idea)

st.divider()
st.caption("Uso responsable: los datos de salud son especialmente protegidos (RGPD). Esta app no guarda nada de lo "
           "que se escribe. Sirve para **ofrecer apoyo voluntario y confidencial**, nunca para seleccionar, "
           "sancionar o despedir. El modelo encuentra asociaciones, no causas.")
