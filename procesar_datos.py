import os
import pandas as pd

archivo = "Data Zeia Prueba - 2026-04-01 al 2026-09-30.csv"
os.makedirs("data_procesada", exist_ok=True)

cols_necesarias = [
    "Fecha",
    "Hora",
    "Tablero",
    "Punto de Medicion",
    "Potencia activa total",
    "Potencia reactiva total",
]

print(
    "Procesando 755 MB con normalización completa de unidades (MW -> kW)..."
)

lista_horaria = []
lista_picos = []
equipos_unicos = set()

llaves_mw = [
    "TG-TR2 (TF-AA)",
    "Llave general TG-TR1",
    "Llave General TGE-TR1",
    "Red normal",
    "Red emergencia",
]

for i, chunk in enumerate(
    pd.read_csv(archivo, usecols=cols_necesarias, chunksize=250000)
):
  chunk["Potencia activa total"] = pd.to_numeric(
      chunk["Potencia activa total"], errors="coerce"
  ).fillna(0)
  chunk["Potencia reactiva total"] = pd.to_numeric(
      chunk["Potencia reactiva total"], errors="coerce"
  ).fillna(0)

  # NORMALIZACIÓN DE UNIDADES DE SENSORES ZEIA:
  # Los analizadores de TG-TR2 (HVAC) y las llaves generales reportan en MW/MVAr -> multiplicar por 1000 para pasar a kW/kVAr
  es_mw = (chunk["Tablero"] == "TG-TR2 (TF-AA) - HVAC") | (
      chunk["Punto de Medicion"].isin(llaves_mw)
  )
  chunk.loc[es_mw, "Potencia activa total"] *= 1000.0
  chunk.loc[es_mw, "Potencia reactiva total"] *= 1000.0

  # Los subtableros derivados de TG-TR1 y TGE-TR1 reportan reactiva en VAr -> dividir entre 1000 para pasar a kVAr
  chunk.loc[~es_mw, "Potencia reactiva total"] /= 1000.0

  pares = (
      chunk[["Tablero", "Punto de Medicion"]]
      .drop_duplicates()
      .itertuples(index=False, name=None)
  )
  equipos_unicos.update(pares)

  chunk["Mes"] = chunk["Fecha"].str.slice(0, 7)
  chunk["Hora_num"] = chunk["Hora"].str.slice(0, 2).astype(int)
  fechas_dt = pd.to_datetime(chunk["Fecha"], errors="coerce")
  dias_es = {
      0: "Lun",
      1: "Mar",
      2: "Mié",
      3: "Jue",
      4: "Vie",
      5: "Sáb",
      6: "Dom",
  }
  chunk["Dia_Semana"] = fechas_dt.dt.day_of_week.map(dias_es)

  def clasificar_franja(h):
    if 18 <= h <= 22:
      return "Hora Punta (18:00-22:59)"
    elif 8 <= h <= 17:
      return "Fuera de Punta Operativo (08:00-17:59)"
    else:
      return "Tienda Cerrada / Consumo Fantasma (23:00-07:59)"

  chunk["Franja"] = chunk["Hora_num"].apply(clasificar_franja)
  chunk["kWh_min"] = chunk["Potencia activa total"] / 60.0
  chunk["kVArh_min"] = chunk["Potencia reactiva total"] / 60.0

  agrupado = chunk.groupby(
      [
          "Mes",
          "Dia_Semana",
          "Hora_num",
          "Franja",
          "Tablero",
          "Punto de Medicion",
      ],
      as_index=False,
  ).agg(
      kWh_total=("kWh_min", "sum"),
      kVArh_total=("kVArh_min", "sum"),
      kW_promedio=("Potencia activa total", "mean"),
      kW_maximo=("Potencia activa total", "max"),
  )
  lista_horaria.append(agrupado)

  solo_hp = chunk[
      (chunk["Hora_num"] >= 18)
      & (chunk["Hora_num"] <= 22)
      & (chunk["Potencia activa total"] > 0)
  ]
  if not solo_hp.empty:
    picos_bloque = solo_hp.groupby(
        ["Mes", "Fecha", "Hora", "Tablero", "Punto de Medicion"], as_index=False
    )["Potencia activa total"].max()
    lista_picos.append(picos_bloque)

  print(f"Bloque {i+1} procesado...")

df_total = pd.concat(lista_horaria, ignore_index=True)
df_final = df_total.groupby(
    ["Mes", "Dia_Semana", "Hora_num", "Franja", "Tablero", "Punto de Medicion"],
    as_index=False,
).agg(
    kWh_total=("kWh_total", "sum"),
    kVArh_total=("kVArh_total", "sum"),
    kW_promedio=("kW_promedio", "mean"),
    kW_maximo=("kW_maximo", "max"),
)
for col in ["kWh_total", "kVArh_total", "kW_promedio", "kW_maximo"]:
  df_final[col] = df_final[col].round(2)

df_final.to_csv("data_procesada/resumen_horario_tableros.csv", index=False)

df_picos = pd.concat(lista_picos, ignore_index=True)
top_picos = df_picos.sort_values(
    "Potencia activa total", ascending=False
).drop_duplicates(subset=["Mes", "Tablero", "Punto de Medicion"])
top_picos.to_csv("data_procesada/auditoria_picos_hp.csv", index=False)

df_equipos = pd.DataFrame(
    sorted(list(equipos_unicos)), columns=["Tablero", "Punto de Medicion"]
)
df_equipos.to_csv("data_procesada/catalogo_equipos.csv", index=False)

print("\n=== ¡DATA 100% NORMALIZADA Y LISTA PARA LA WEB! ===")


