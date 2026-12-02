"""Radar Laboral · Procesado de datos.

Lee los microdatos originales de la Encuesta de Salud de España 2023 (data/raw),
une la tabla de adultos con la del hogar, se queda con las personas que trabajan,
recodifica las variables y guarda el resultado en data/processed/ocupados_ml.csv.

Se ejecuta desde la carpeta principal del proyecto:
    python src/data_processing.py

Es el mismo proceso que el notebook 01_Fuentes.ipynb, pero en un script.
"""
import numpy as np
import pandas as pd

RAW = "data/raw/"
PROCESSED = "data/processed/"


def cargar_y_unir():
    """Carga adultos y hogar, los une por hogar y persona y se queda con quien trabaja (A11 = 1)."""
    adultos = pd.read_csv(RAW + "ESdEadulto_2023.tab", sep="\t")
    hogar = pd.read_csv(RAW + "ESdEhogar_2023.tab", sep="\t")

    encuesta = adultos.merge(hogar[["IDENTHOGAR", "NORDEN", "A11"]],
                             left_on=["IDENTHOGAR", "NORDENa"],
                             right_on=["IDENTHOGAR", "NORDEN"],
                             how="left")
    encuesta = encuesta[encuesta["A11"] == 1].copy()
    return encuesta


def recodificar(encuesta):
    """Pasa los códigos de la encuesta a variables que se entienden (mismas reglas que el EDA)."""
    df = pd.DataFrame()

    # Targets
    df["ausencia"] = encuesta["E1"].map({1: 1, 2: 0})
    dias = encuesta["E2"].replace(999, np.nan)
    dias[encuesta["E1"] == 2] = 0
    df["dias_ausencia"] = dias
    df["baja_larga"] = np.where(dias >= 30, 1, 0)
    df.loc[dias.isna(), "baja_larga"] = np.nan

    # Persona
    df["sexo"] = encuesta["SEXOa"].map({1: "Hombre", 2: "Mujer"})
    df["edad"] = encuesta["EDADa"]
    comunidades = {1: "Andalucia", 2: "Aragon", 3: "Asturias", 4: "Baleares", 5: "Canarias", 6: "Cantabria",
                   7: "Castilla y Leon", 8: "Castilla-La Mancha", 9: "Cataluña", 10: "C. Valenciana",
                   11: "Extremadura", 12: "Galicia", 13: "Madrid", 14: "Murcia", 15: "Navarra",
                   16: "Pais Vasco", 17: "La Rioja", 18: "Ceuta", 19: "Melilla"}
    df["ccaa"] = encuesta["CCAA"].map(comunidades)
    df["nivel_estudios"] = encuesta["NIVEST"].replace(99, np.nan)
    df["vive_en_pareja"] = encuesta["A4"].map({1: 1, 2: 1, 3: 0})
    df["nacido_espana"] = encuesta["A1a"].map({1: 1, 2: 0})
    df["clase_social"] = encuesta["CLASE_PR"].replace(9, np.nan)

    # Trabajo
    contrato = {1: "Funcionario", 2: "Indefinido", 3: "Temporal", 4: "Sin contrato",
                5: "Autonomo", 6: "Autonomo", 7: "Otro", 8: "Otro", 9: "Otro"}
    df["tipo_contrato"] = encuesta["B8"].map(contrato)
    df["jornada_parcial"] = encuesta["B11"].map({1: 0, 2: 1})
    jornada = {1: "Partida", 2: "Mañana", 3: "Tarde", 4: "Noche", 5: "Reducida",
               6: "Turnos", 7: "Irregular", 8: "Otra"}
    df["tipo_jornada"] = encuesta["B12"].map(jornada)
    df["personas_a_cargo"] = encuesta["B10"].replace(9, np.nan)
    ocupaciones = {0: "Militares", 1: "Directivos", 2: "Profesionales cientificos", 3: "Tecnicos de apoyo",
                   4: "Administrativos", 5: "Servicios y ventas", 6: "Agricultura cualificados",
                   7: "Industria y construccion cualificados", 8: "Operadores de maquinaria",
                   9: "Ocupaciones elementales"}
    df["grupo_ocupacion"] = (encuesta["B14a_2"] // 100).where(encuesta["B14a_2"] > 0).map(ocupaciones)
    division = (encuesta["B13a_2"] // 10).where(encuesta["B13a_2"] > 0)
    df["sector"] = pd.cut(division,
                          bins=[0, 3, 39, 43, 47, 53, 56, 82, 84, 85, 88, 99],
                          labels=["Agricultura", "Industria", "Construccion", "Comercio", "Transporte",
                                  "Hosteleria", "Servicios a empresas", "Administracion publica",
                                  "Educacion", "Sanidad y servicios sociales", "Otros servicios"])
    df["esfuerzo_fisico"] = encuesta["O1"].where(encuesta["O1"] <= 4)
    df["estres_trabajo"] = encuesta["H3"].where(encuesta["H3"] <= 7)
    df["satisfaccion_trabajo"] = encuesta["H4"].where(encuesta["H4"] <= 7)

    # Salud
    df["salud_percibida"] = encuesta["C1"]
    df["enfermedad_cronica"] = encuesta["C2"].map({1: 1, 2: 0})
    df["limitacion"] = encuesta["C3a"].map({1: 2, 2: 1, 3: 0})
    df["dolor"] = encuesta["G7"].where(encuesta["G7"] <= 6)
    df["dolor_interfiere"] = encuesta["G8"].where(encuesta["G8"] <= 5)
    df.loc[df["dolor"] == 1, "dolor_interfiere"] = 1
    df["dificultad_concentrarse"] = encuesta["F8"].where(encuesta["F8"] <= 4)

    problemas = {"lumbar": 8, "cervical": 7, "artrosis": 6, "depresion": 21, "ansiedad_cronica": 22,
                 "otros_mentales": 23, "migrana": 25, "tension_alta": 1, "alergia": 9, "asma": 10,
                 "lesion_accidente": 33}
    for nombre, numero in problemas.items():
        valor = encuesta["C5b_" + str(numero)].map({1: 1, 2: 0})
        valor[encuesta["C5a_" + str(numero)] == 2] = 0
        df[nombre] = valor

    df["severidad_depresiva"] = encuesta["SEVERIDAD_DEPRESIVA"].replace(9, np.nan)
    df["bienestar"] = encuesta["INDICE_BIENESTAR"].where(encuesta["INDICE_BIENESTAR"] <= 100)

    # Hábitos y apoyo
    df["imc"] = encuesta["IMC"].replace(9, np.nan)
    df["actividad_fisica"] = encuesta["O2"].replace(9, np.nan)
    df["horas_sentado"] = encuesta["O10_1"].where(encuesta["O10_1"] <= 24)
    df["fuma"] = encuesta["Q1"].map({1: 1, 2: 1, 3: 0, 4: 0})
    df["apoyo_social"] = encuesta["S1"].replace(9, np.nan)
    df["cuida_a_alguien"] = encuesta["T1"].map({1: 1, 2: 0})

    # Sin target no sirve para aprender
    df = df[df["ausencia"].notna()].reset_index(drop=True)
    return df


if __name__ == "__main__":
    encuesta = cargar_y_unir()
    print("Ocupados:", len(encuesta))
    df = recodificar(encuesta)
    df.to_csv(PROCESSED + "ocupados_ml.csv", index=False)
    print("Guardado", PROCESSED + "ocupados_ml.csv", df.shape)
