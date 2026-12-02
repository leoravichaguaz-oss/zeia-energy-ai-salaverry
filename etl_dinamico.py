import gzip
import io
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODELO_EXTRACCION_PRINCIPAL = "gemini-3.8-flash"
MODELO_EXTRACCION_RESPALDO = "gemini-3.5-flash-lite"

# Reglas de integridad del caso historico Salaverry (nunca mezclar totalizadores con sub-medidores)
TOTALIZADORES_SALAVERRY = [
    "TG-TR2 (TF-AA)",
    "Llave general TG-TR1",
    "Llave General TGE-TR1",
]

SUB_HVAC_SALAVERRY = [
    "Chiller 1",
    "Chiller 2",
    "TF-BAHS",
    "TF-BAHP",
    "TF-UMAS 1",
    "TF-UMAS 2",
    "SUBTD TG-TR2 (TF-AA1)",
    "TF-VM",
]

SUB_ALUMBRADO_SALAVERRY = [
    "Tablero TD-A1 (Alumbrado Primer Piso)",
    "Tablero TD-A2 (Alumbrado Segundo Piso)",
    "Tablero TD-A3 (Alumbrado  Tercer Piso)",
    "Tablero TD-A4 (Alumbrado Cuarto Piso)",
]

COLUMNAS_RECIBOS = [
    "Mes",
    "Energia_HP_MWh",
    "Energia_HFP_MWh",
    "Energia_Total_MWh",
    "Tarifa_Energia_USD_MWh",
    "Demanda_Max_HP_kW",
    "Demanda_Max_HFP_kW",
    "Potencia_Coincidente_kW",
    "Fecha_Pico_Coincidente",
    "Multa_Reactiva_Soles_sin_IGV",
    "Peaje_Principal_Soles_sin_IGV",
    "Total_USD_con_IGV",
    "Total_Soles_con_IGV",
]

COLUMNAS_RESUMEN = [
    "Mes",
    "Dia_Semana",
    "Hora_num",
    "Franja",
    "Tablero",
    "Punto de Medicion",
    "kWh_total",
    "kVArh_total",
    "kW_promedio",
    "kW_maximo",
]

COLUMNAS_PICOS = [
    "Mes",
    "Fecha",
    "Hora",
    "Tablero",
    "Punto de Medicion",
    "Potencia activa total",
]

COLUMNAS_MAPEO = [
    "codigo_csv",
    "tablero_unifilar",
    "nombre_gerencial",
]

DIAS_ES = {
    0: "Lun",
    1: "Mar",
    2: "Mié",
    3: "Jue",
    4: "Vie",
    5: "Sáb",
    6: "Dom",
}


class ReciboElectricoSchema(BaseModel):
    Mes: str = Field(description="Mes facturado en formato YYYY-MM, por ejemplo 2026-10.")
    Energia_HP_MWh: float = Field(description="Energia activa en Hora Punta en MWh.")
    Energia_HFP_MWh: float = Field(description="Energia activa Fuera de Punta en MWh.")
    Energia_Total_MWh: float = Field(description="Energia activa total facturada en MWh.")
    Tarifa_Energia_USD_MWh: float = Field(description="Precio unitario de energia en USD/MWh.")
    Demanda_Max_HP_kW: float = Field(description="Demanda maxima registrada en Hora Punta en kW.")
    Demanda_Max_HFP_kW: float = Field(description="Demanda maxima registrada Fuera de Punta en kW.")
    Potencia_Coincidente_kW: float = Field(description="Demanda mensual coincidente facturada en kW.")
    Fecha_Pico_Coincidente: str = Field(description="Fecha y hora del pico coincidente en formato DD/MM/YYYY HH:MM.")
    Multa_Reactiva_Soles_sin_IGV: float = Field(description="Cobro por exceso de energia reactiva inductiva en Soles sin IGV.")
    Peaje_Principal_Soles_sin_IGV: float = Field(description="Cargo de peaje principal de transmision en Soles sin IGV.")
    Total_USD_con_IGV: float = Field(description="Monto total a pagar en dolares incluyendo IGV.")
    Total_Soles_con_IGV: float = Field(description="Monto total a pagar en soles incluyendo IGV.")


def clasificar_franja(hora: int) -> str:
    if 8 <= hora <= 17:
        return "Fuera de Punta Operativo (08:00-17:59)"
    if 18 <= hora <= 22:
        return "Hora Punta (18:00-22:59)"
    return "Tienda Cerrada / Consumo Fantasma (23:00-07:59)"


def resolver_carpeta_datos() -> Path:
    base = Path(__file__).parent
    if (base / "data_procesada" / "recibos_kallpa_6m.csv").exists():
        return base / "data_procesada"
    return base


def _enriquecer_dataset(
    df_recibos: pd.DataFrame,
    df_resumen: pd.DataFrame,
    df_picos: pd.DataFrame,
    df_mapeo: pd.DataFrame,
    df_catalogo: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, Any]:
    recibos = df_recibos.copy()
    for col in COLUMNAS_RECIBOS:
        if col not in recibos.columns:
            recibos[col] = 0.0 if col not in ("Mes", "Fecha_Pico_Coincidente") else "No especificado"
    recibos = recibos[COLUMNAS_RECIBOS].sort_values("Mes").reset_index(drop=True)

    mapeo = df_mapeo.copy()
    for col in COLUMNAS_MAPEO:
        if col not in mapeo.columns:
            mapeo[col] = ""
    mapeo = mapeo[COLUMNAS_MAPEO].drop_duplicates(subset=["codigo_csv"]).reset_index(drop=True)

    resumen = df_resumen.copy()
    if "Tablero" not in resumen.columns:
        resumen["Tablero"] = "General"
    resumen = resumen.drop(columns=[c for c in ["codigo_csv", "tablero_unifilar", "nombre_gerencial"] if c in resumen.columns])
    resumen = resumen.merge(mapeo, left_on="Punto de Medicion", right_on="codigo_csv", how="left")
    resumen["tablero_unifilar"] = resumen["tablero_unifilar"].fillna(resumen["Tablero"])
    resumen["nombre_gerencial"] = resumen["nombre_gerencial"].fillna(resumen["Punto de Medicion"])
    resumen["kWh_limpio"] = pd.to_numeric(resumen["kWh_total"], errors="coerce").fillna(0.0).clip(lower=0.0)
    resumen["kVArh_total"] = pd.to_numeric(resumen["kVArh_total"], errors="coerce").fillna(0.0)
    resumen["kW_promedio"] = pd.to_numeric(resumen["kW_promedio"], errors="coerce").fillna(0.0)
    resumen["kW_maximo"] = pd.to_numeric(resumen["kW_maximo"], errors="coerce").fillna(0.0)
    resumen["Hora_num"] = pd.to_numeric(resumen["Hora_num"], errors="coerce").fillna(0).astype(int)

    picos = df_picos.copy()
    if "Tablero" not in picos.columns:
        picos["Tablero"] = "General"
    picos = picos.drop(columns=[c for c in ["codigo_csv", "tablero_unifilar", "nombre_gerencial"] if c in picos.columns])
    picos = picos.merge(mapeo, left_on="Punto de Medicion", right_on="codigo_csv", how="left")
    picos["tablero_unifilar"] = picos["tablero_unifilar"].fillna(picos["Tablero"])
    picos["nombre_gerencial"] = picos["nombre_gerencial"].fillna(picos["Punto de Medicion"])
    picos["Potencia activa total"] = pd.to_numeric(picos["Potencia activa total"], errors="coerce").fillna(0.0)

    catalogo = df_catalogo.copy()
    if "Punto de Medicion" not in catalogo.columns:
        catalogo = pd.DataFrame({"Punto de Medicion": resumen["Punto de Medicion"].dropna().unique()})
    if "Tablero" not in catalogo.columns:
        catalogo["Tablero"] = "General"
    catalogo = catalogo[["Tablero", "Punto de Medicion"]].drop_duplicates().reset_index(drop=True)

    return {
        "df_recibos": recibos,
        "df_resumen": resumen,
        "df_picos": picos,
        "df_mapeo": mapeo,
        "df_catalogo": catalogo,
        "meta": meta,
    }


def cargar_dataset_historico() -> dict[str, Any]:
    data_dir = resolver_carpeta_datos()
    df_recibos = pd.read_csv(data_dir / "recibos_kallpa_6m.csv")
    df_resumen = pd.read_csv(data_dir / "resumen_horario_tableros.csv")
    df_picos = pd.read_csv(data_dir / "auditoria_picos_hp.csv")
    df_mapeo = pd.read_csv(data_dir / "mapeo_tableros.csv")
    df_catalogo = pd.read_csv(data_dir / "catalogo_equipos.csv")

    meta = {
        "nombre_sede": "Tiendas Peruanas S.A. - Oechsle Salaverry",
        "suministro": "2624580 (Chavarria 220 kV)",
        "origen": "Historico precargado (Abril - Setiembre 2026)",
        "es_historico": True,
        "incluye_unifilar_salaverry": True,
        "notas_infraestructura": (
            "Media Tension 22.9 kV con TR-1 (630 kVA, 380/220 V -> TG-TR1 y TGE-TR1 via TTA-TR1, "
            "Grupo Electrogeno 300 kW Prime) y TR-2 (1,250 kVA, 460 V -> TG-TR2 Aire Acondicionado). "
            "Bancos de condensadores existentes: 100 kVAR (3 escalones) en TG-TR1 operativo y "
            "220.8 kVAR (5 escalones) en TG-TR2 subcompensando cronicamente."
        ),
    }
    return _enriquecer_dataset(df_recibos, df_resumen, df_picos, df_mapeo, df_catalogo, meta)


def extraer_recibo_pdf(pdf_bytes: bytes, api_key: str) -> pd.DataFrame:
    if not api_key:
        raise ValueError("Se requiere una API Key de Gemini para extraer datos desde PDF.")

    client = genai.Client(api_key=api_key)
    prompt = (
        "Extrae exactamente los datos de facturacion de este recibo electrico peruano "
        "(Cliente Libre o regulado). No estimes ni inventes cifras. "
        "Si un campo numerico no aparece en el documento, devuelve 0.0. "
        "Convierte energias a MWh si aparecen en kWh."
    )
    contenido = [
        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
        prompt,
    ]
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ReciboElectricoSchema,
        temperature=0.0,
    )

    try:
        response = client.models.generate_content(
            model=MODELO_EXTRACCION_PRINCIPAL,
            contents=contenido,
            config=config,
        )
    except Exception:
        response = client.models.generate_content(
            model=MODELO_EXTRACCION_RESPALDO,
            contents=contenido,
            config=config,
        )

    registro = ReciboElectricoSchema.model_validate_json(response.text).model_dump()
    return pd.DataFrame([registro], columns=COLUMNAS_RECIBOS)


def _encontrar_columna(columnas: list[str], candidatos: list[str]) -> str | None:
    mapa_lower = {c.strip().lower(): c for c in columnas}
    for cand in candidatos:
        if cand.lower() in mapa_lower:
            return mapa_lower[cand.lower()]
    for col in columnas:
        col_l = col.strip().lower()
        for cand in candidatos:
            if cand.lower() in col_l:
                return col
    return None


def _es_llave_general(nombre_punto: str) -> bool:
    texto = str(nombre_punto).upper()
    claves = ["TG-TR2", "TG-TR1", "TGE-TR1", "LLAVE", "GENERAL", "TOTAL", "ACOMETIDA", "PRINCIPAL"]
    return any(k in texto for k in claves)


def procesar_telemetria_csv(
    file_obj: BinaryIO,
    filename: str,
    mes_fallback: str = "2026-10",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Lee archivos .csv o .csv.gz en bloques de 100,000 filas.
    Soporta tanto telemetria cruda de Zeia como archivos ya resumidos en formato canonico.
    Detecta automaticamente escala MW -> kW en llaves generales cuando la mediana < 1.5.
    """
    raw_bytes = file_obj.read()
    es_gz = filename.lower().endswith(".gz")
    buffer_muestra = (
        gzip.open(io.BytesIO(raw_bytes), "rt", encoding="utf-8", errors="replace")
        if es_gz
        else io.BytesIO(raw_bytes)
    )

    muestra = pd.read_csv(buffer_muestra, nrows=5000)
    cols = muestra.columns.tolist()

    # Caso A: El usuario subio un CSV que ya cumple el esquema de resumen_horario_tableros.csv
    if {"Mes", "Dia_Semana", "Hora_num", "Punto de Medicion", "kWh_total"}.issubset(set(cols)):
        buffer_full = (
            gzip.open(io.BytesIO(raw_bytes), "rt", encoding="utf-8", errors="replace")
            if es_gz
            else io.BytesIO(raw_bytes)
        )
        df_res = pd.read_csv(buffer_full)
        if "Franja" not in df_res.columns:
            df_res["Franja"] = df_res["Hora_num"].astype(int).apply(clasificar_franja)
        if "Tablero" not in df_res.columns:
            df_res["Tablero"] = "General"
        if "kVArh_total" not in df_res.columns:
            df_res["kVArh_total"] = 0.0
        if "kW_promedio" not in df_res.columns:
            df_res["kW_promedio"] = df_res["kWh_total"]
        if "kW_maximo" not in df_res.columns:
            df_res["kW_maximo"] = df_res["kW_promedio"]

        hp = df_res[df_res["Hora_num"].between(18, 22)].copy()
        if not hp.empty:
            idx_max = hp.groupby(["Mes", "Tablero", "Punto de Medicion"])["kW_maximo"].idxmax()
            picos = hp.loc[idx_max, ["Mes", "Tablero", "Punto de Medicion", "Hora_num", "kW_maximo"]].copy()
            picos["Fecha"] = picos["Mes"].astype(str) + "-15"
            picos["Hora"] = picos["Hora_num"].astype(int).apply(lambda h: f"{h:02d}:00")
            picos = picos.rename(columns={"kW_maximo": "Potencia activa total"})[COLUMNAS_PICOS]
        else:
            picos = pd.DataFrame(columns=COLUMNAS_PICOS)

        catalogo = df_res[["Tablero", "Punto de Medicion"]].drop_duplicates().reset_index(drop=True)
        return df_res[COLUMNAS_RESUMEN], picos.reset_index(drop=True), catalogo

    # Caso B: Telemetria cruda (procesamiento por chunks de 100,000 filas)
    col_fecha = _encontrar_columna(cols, ["Fecha", "Timestamp", "Datetime", "Date", "Tiempo", "fecha_hora"])
    col_hora = _encontrar_columna(cols, ["Hora", "Time", "Hour"])
    col_punto = _encontrar_columna(cols, ["Punto de Medicion", "Punto", "Medidor", "Equipo", "Circuito", "Device", "Sensor"])
    col_tablero = _encontrar_columna(cols, ["Tablero", "Panel", "Grupo", "Sistema"])
    col_kw = _encontrar_columna(cols, ["Potencia activa total", "Potencia activa", "kW", "P_kW", "Active Power", "Potencia"])
    col_kvar = _encontrar_columna(cols, ["Potencia reactiva total", "Potencia reactiva", "kVAr", "Q_kVAr", "Reactive Power"])

    if not col_fecha or not col_kw:
        raise ValueError(
            "El CSV de telemetria debe contener al menos una columna de fecha/hora y una columna de potencia activa."
        )

    # Paso 1: Detectar que llaves generales vienen en escala MW (mediana positiva < 1.5)
    puntos_en_mw: set[str] = set()
    muestra[col_kw] = pd.to_numeric(muestra[col_kw], errors="coerce")
    if col_punto:
        for pt, grp in muestra.groupby(col_punto):
            if _es_llave_general(str(pt)):
                positivos = grp[col_kw][grp[col_kw] > 0.001]
                if not positivos.empty and float(positivos.median()) < 1.5:
                    puntos_en_mw.add(str(pt))
    else:
        positivos = muestra[col_kw][muestra[col_kw] > 0.001]
        if not positivos.empty and float(positivos.median()) < 1.5:
            puntos_en_mw.add("Medidor Principal")

    # Estimar paso temporal en horas a partir de la muestra (por defecto 1 minuto = 1/60 h o 15 min = 0.25 h)
    serie_ts_muestra = (
        muestra[col_fecha].astype(str) + " " + muestra[col_hora].astype(str)
        if col_hora and col_hora != col_fecha
        else muestra[col_fecha]
    )
    ts_muestra = pd.to_datetime(serie_ts_muestra, errors="coerce").dropna().sort_values().unique()
    if len(ts_muestra) >= 2:
        diffs_min = pd.Series(ts_muestra).diff().dt.total_seconds().dropna() / 60.0
        diffs_pos = diffs_min[diffs_min > 0]
        dt_horas = float(diffs_pos.median()) / 60.0 if not diffs_pos.empty else (1.0 / 60.0)
        if dt_horas > 1.0:
            dt_horas = 1.0
    else:
        dt_horas = 1.0 / 60.0

    # Paso 2: Lectura por bloques (chunksize=100_000)
    reader_src = (
        gzip.open(io.BytesIO(raw_bytes), "rt", encoding="utf-8", errors="replace")
        if es_gz
        else io.BytesIO(raw_bytes)
    )
    acumulados = []
    picos_chunks = []

    for chunk in pd.read_csv(reader_src, chunksize=100_000):
        serie_ts_chunk = (
            chunk[col_fecha].astype(str) + " " + chunk[col_hora].astype(str)
            if col_hora and col_hora != col_fecha
            else chunk[col_fecha]
        )
        chunk["_ts"] = pd.to_datetime(serie_ts_chunk, errors="coerce")
        chunk = chunk.dropna(subset=["_ts"])
        if chunk.empty:
            continue

        chunk["Punto de Medicion"] = chunk[col_punto].astype(str) if col_punto else "Medidor Principal"
        chunk["Tablero"] = chunk[col_tablero].astype(str) if col_tablero else "General"
        chunk["_kw"] = pd.to_numeric(chunk[col_kw], errors="coerce").fillna(0.0)
        chunk["_kvar"] = pd.to_numeric(chunk[col_kvar], errors="coerce").fillna(0.0) if col_kvar else 0.0

        # Normalizacion automatica MW -> kW
        if puntos_en_mw:
            mask_mw = chunk["Punto de Medicion"].isin(puntos_en_mw)
            chunk.loc[mask_mw, "_kw"] = chunk.loc[mask_mw, "_kw"] * 1000.0
            chunk.loc[mask_mw, "_kvar"] = chunk.loc[mask_mw, "_kvar"] * 1000.0

        chunk["Mes"] = chunk["_ts"].dt.strftime("%Y-%m")
        chunk["Dia_Semana"] = chunk["_ts"].dt.dayofweek.map(DIAS_ES)
        chunk["Hora_num"] = chunk["_ts"].dt.hour.astype(int)
        chunk["Franja"] = chunk["Hora_num"].apply(clasificar_franja)

        agg = (
            chunk.groupby(["Mes", "Dia_Semana", "Hora_num", "Franja", "Tablero", "Punto de Medicion"], as_index=False)
            .agg(
                sum_kw=("_kw", "sum"),
                sum_kvar=("_kvar", "sum"),
                cnt=("_kw", "count"),
                kW_maximo=("_kw", "max"),
            )
        )
        acumulados.append(agg)

        hp_chunk = chunk[chunk["Hora_num"].between(18, 22)]
        if not hp_chunk.empty:
            idx_hp = hp_chunk.groupby(["Mes", "Tablero", "Punto de Medicion"])["_kw"].idxmax()
            p_sub = hp_chunk.loc[idx_hp, ["Mes", "_ts", "Tablero", "Punto de Medicion", "_kw"]].copy()
            picos_chunks.append(p_sub)

    if not acumulados:
        raise ValueError("No se encontraron registros con marcas de tiempo validas en el archivo CSV.")

    df_all = pd.concat(acumulados, ignore_index=True)
    df_res = (
        df_all.groupby(["Mes", "Dia_Semana", "Hora_num", "Franja", "Tablero", "Punto de Medicion"], as_index=False)
        .agg(
            sum_kw=("sum_kw", "sum"),
            sum_kvar=("sum_kvar", "sum"),
            cnt=("cnt", "sum"),
            kW_maximo=("kW_maximo", "max"),
        )
    )
    df_res["kWh_total"] = (df_res["sum_kw"] * dt_horas).round(2)
    df_res["kVArh_total"] = (df_res["sum_kvar"] * dt_horas).round(2)
    df_res["kW_promedio"] = (df_res["sum_kw"] / df_res["cnt"].replace(0, 1)).round(2)
    df_res["kW_maximo"] = df_res["kW_maximo"].round(2)
    df_res = df_res[COLUMNAS_RESUMEN]

    if picos_chunks:
        df_p_all = pd.concat(picos_chunks, ignore_index=True)
        idx_final = df_p_all.groupby(["Mes", "Tablero", "Punto de Medicion"])["_kw"].idxmax()
        df_picos = df_p_all.loc[idx_final].copy()
        df_picos["Fecha"] = df_picos["_ts"].dt.strftime("%Y-%m-%d")
        df_picos["Hora"] = df_picos["_ts"].dt.strftime("%H:%M")
        df_picos["Potencia activa total"] = df_picos["_kw"].round(2)
        df_picos = df_picos[COLUMNAS_PICOS].reset_index(drop=True)
    else:
        df_picos = pd.DataFrame(columns=COLUMNAS_PICOS)

    df_catalogo = df_res[["Tablero", "Punto de Medicion"]].drop_duplicates().reset_index(drop=True)
    if df_res["Mes"].isna().all():
        df_res["Mes"] = mes_fallback

    return df_res, df_picos, df_catalogo


def procesar_mapeo_unifilar(
    file_obj: BinaryIO | None,
    filename: str | None,
    puntos_medicion: list[str],
) -> pd.DataFrame:
    """
    Cruza un CSV/XLSX de mapeo o cuadro de cargas con los puntos de medicion detectados.
    Si no se proporciona archivo o faltan codigos, completa automaticamente con mapeo 1:1.
    """
    base_puntos = pd.DataFrame({"codigo_csv": sorted(set(str(p) for p in puntos_medicion if pd.notna(p)))})

    if file_obj is None or not filename:
        base_puntos["tablero_unifilar"] = "General"
        base_puntos["nombre_gerencial"] = base_puntos["codigo_csv"]
        return base_puntos[COLUMNAS_MAPEO]

    raw_bytes = file_obj.read()
    if filename.lower().endswith((".xlsx", ".xls")):
        df_up = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        df_up = pd.read_csv(io.BytesIO(raw_bytes))

    cols = df_up.columns.tolist()
    col_cod = _encontrar_columna(cols, ["codigo_csv", "Punto de Medicion", "Codigo", "Medidor", "Value"])
    col_tab = _encontrar_columna(cols, ["tablero_unifilar", "Tablero", "Panel", "Origen"])
    col_ger = _encontrar_columna(cols, ["nombre_gerencial", "Descripcion", "Area", "Equipo", "Nombre"])

    if col_cod and col_ger:
        df_norm = pd.DataFrame(
            {
                "codigo_csv": df_up[col_cod].astype(str),
                "tablero_unifilar": df_up[col_tab].astype(str) if col_tab else "General",
                "nombre_gerencial": df_up[col_ger].astype(str),
            }
        ).drop_duplicates(subset=["codigo_csv"])

        merged = base_puntos.merge(df_norm, on="codigo_csv", how="left")
        merged["tablero_unifilar"] = merged["tablero_unifilar"].fillna("General")
        merged["nombre_gerencial"] = merged["nombre_gerencial"].fillna(merged["codigo_csv"])
        return merged[COLUMNAS_MAPEO]

    # Tolerante a fallos si el Excel es una extraccion bruta de AutoCAD sin columnas estandar
    base_puntos["tablero_unifilar"] = "Unifilar Importado"
    base_puntos["nombre_gerencial"] = base_puntos["codigo_csv"]
    return base_puntos[COLUMNAS_MAPEO]


def resumir_subtableros_unifilar(raw_bytes: bytes, filename: str) -> str:
    """
    Extrae del Excel/CSV del diagrama unifilar los subtableros secundarios y cargas
    (incluso aquellos sin sensor en el CSV de telemetria) para inyectarlos al agente IA.
    """
    try:
        if filename.lower().endswith((".xlsx", ".xls")):
            df_u = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            df_u = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception:
        return ""

    if df_u.empty:
        return ""

    cols = df_u.columns.tolist()
    col_cod = _encontrar_columna(cols, ["codigo_csv", "Punto de Medicion", "Codigo", "Medidor"])
    col_ger = _encontrar_columna(cols, ["nombre_gerencial", "Descripcion", "Area", "Equipo", "Nombre"])

    # Caso 1: Tabla estructurada de tableros y cuadros de carga
    if col_cod and col_ger:
        filas_txt = []
        for _, r in df_u.dropna(subset=[col_cod]).head(30).iterrows():
            extras = [
                f"{c}={r[c]}"
                for c in cols
                if c not in (col_cod, col_ger) and pd.notna(r[c]) and str(r[c]).strip() != ""
            ]
            sufijo = f" ({', '.join(extras[:3])})" if extras else ""
            filas_txt.append(f"{r[col_cod]}: {r[col_ger]}{sufijo}")
        if filas_txt:
            return ("Subtableros y cargas del unifilar cargado: " + "; ".join(filas_txt))[:1400]

    # Caso 2: Extraccion bruta de AutoCAD (columnas Value / Contents)
    col_val = _encontrar_columna(cols, ["Value", "Contents", "Texto"])
    if col_val:
        patron = r"(?:TD-|TDE-|TDF-|TF-|TG-|TGE-|TTA-|CHILL|UMA|UPS|C\.I\.|M\.D\.|kVA|kVAR)"
        serie = df_u[col_val].dropna().astype(str).str.strip()
        filtrados = serie[serie.str.contains(patron, case=False, regex=True)].unique().tolist()
        if filtrados:
            return ("Elementos extraidos del diagrama unifilar: " + ", ".join(filtrados[:45]))[:1400]

    return ""


def construir_telemetria_desde_recibo(df_recibos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Genera un perfil horario estimado de respaldo cuando el gerente carga unicamente un recibo PDF
    sin archivo de telemetria CSV, permitiendo que KPIs, graficos y agente funcionen sin error.
    """
    fila = df_recibos.iloc[0]
    mes = str(fila["Mes"])
    energia_kwh = float(fila["Energia_Total_MWh"]) * 1000.0
    pico_hp = float(fila["Demanda_Max_HP_kW"]) if float(fila["Demanda_Max_HP_kW"]) > 0 else 450.0
    multa = float(fila["Multa_Reactiva_Soles_sin_IGV"])

    pesos_hora = np.array(
        [
            0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.10, 0.16,
            0.35, 0.68, 0.96, 0.98, 1.00, 0.99, 0.99, 0.98,
            0.97, 0.97, 0.98, 0.96, 0.88, 0.52, 0.24, 0.10,
        ]
    )
    pesos_hora = pesos_hora / pesos_hora.sum()

    registros = []
    for dia in ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]:
        factor_dia = 1.06 if dia in ("Sáb", "Dom") else 0.98
        energia_dia_bloque = (energia_kwh / 7.0) * factor_dia
        for hora in range(24):
            kwh_h = energia_dia_bloque * pesos_hora[hora]
            kw_prom = kwh_h / 4.3
            kw_max = min(pico_hp, kw_prom * 1.18)
            kvarh_h = kwh_h * (0.48 if multa > 0 else 0.18)
            registros.append(
                {
                    "Mes": mes,
                    "Dia_Semana": dia,
                    "Hora_num": hora,
                    "Franja": clasificar_franja(hora),
                    "Tablero": "Suministro Principal",
                    "Punto de Medicion": "Medidor Facturacion Principal",
                    "kWh_total": round(kwh_h, 2),
                    "kVArh_total": round(kvarh_h, 2),
                    "kW_promedio": round(kw_prom, 2),
                    "kW_maximo": round(kw_max, 2),
                }
            )

    df_res = pd.DataFrame(registros, columns=COLUMNAS_RESUMEN)
    fecha_pico = str(fila.get("Fecha_Pico_Coincidente", f"{mes}-15 19:00"))
    partes = fecha_pico.split(" ")
    f_str = partes[0] if len(partes) > 0 else f"{mes}-15"
    h_str = partes[1] if len(partes) > 1 else "19:00"

    df_picos = pd.DataFrame(
        [
            {
                "Mes": mes,
                "Fecha": f_str,
                "Hora": h_str,
                "Tablero": "Suministro Principal",
                "Punto de Medicion": "Medidor Facturacion Principal",
                "Potencia activa total": round(pico_hp, 2),
            }
        ],
        columns=COLUMNAS_PICOS,
    )
    df_cat = pd.DataFrame(
        [{"Tablero": "Suministro Principal", "Punto de Medicion": "Medidor Facturacion Principal"}]
    )
    return df_res, df_picos, df_cat


def ensamblar_dataset_dinamico(
    nombre_sede: str,
    df_recibos: pd.DataFrame | None,
    df_resumen: pd.DataFrame | None,
    df_picos: pd.DataFrame | None,
    df_catalogo: pd.DataFrame | None,
    df_mapeo: pd.DataFrame | None,
    dataset_base_historico: dict[str, Any] | None = None,
    anexar_al_historico: bool = False,
    notas_extra_unifilar: str = "",
) -> dict[str, Any]:
    if df_recibos is None and df_resumen is None:
        raise ValueError("Sube al menos un recibo en PDF o un archivo CSV de telemetria.")

    if df_resumen is None and df_recibos is not None:
        df_resumen, df_picos, df_catalogo = construir_telemetria_desde_recibo(df_recibos)

    if df_recibos is None and df_resumen is not None:
        # Construir resumen financiero base a partir del CSV si no se subio recibo PDF
        meses = sorted(df_resumen["Mes"].unique().tolist())
        filas_rec = []
        for m in meses:
            sub = df_resumen[df_resumen["Mes"] == m]
            kwh_hp = float(sub[sub["Hora_num"].between(18, 22)]["kWh_total"].clip(lower=0).sum())
            kwh_tot = float(sub["kWh_total"].clip(lower=0).sum())
            kwh_hfp = max(0.0, kwh_tot - kwh_hp)
            sub_hp = sub[sub["Hora_num"].between(18, 22)]
            sub_hfp = sub[~sub["Hora_num"].between(18, 22)]
            pico_hp = float(sub_hp["kW_maximo"].max()) if not sub_hp.empty else 0.0
            pico_hfp = float(sub_hfp["kW_maximo"].max()) if not sub_hfp.empty else 0.0
            filas_rec.append(
                {
                    "Mes": m,
                    "Energia_HP_MWh": round(kwh_hp / 1000.0, 3),
                    "Energia_HFP_MWh": round(kwh_hfp / 1000.0, 3),
                    "Energia_Total_MWh": round(kwh_tot / 1000.0, 2),
                    "Tarifa_Energia_USD_MWh": 0.0,
                    "Demanda_Max_HP_kW": round(pico_hp, 2),
                    "Demanda_Max_HFP_kW": round(pico_hfp, 2),
                    "Potencia_Coincidente_kW": round(pico_hp * 0.92, 2),
                    "Fecha_Pico_Coincidente": f"{m}-15 19:00",
                    "Multa_Reactiva_Soles_sin_IGV": 0.0,
                    "Peaje_Principal_Soles_sin_IGV": 0.0,
                    "Total_USD_con_IGV": 0.0,
                    "Total_Soles_con_IGV": 0.0,
                }
            )
        df_recibos = pd.DataFrame(filas_rec, columns=COLUMNAS_RECIBOS)

    if df_mapeo is None:
        df_mapeo = procesar_mapeo_unifilar(None, None, df_resumen["Punto de Medicion"].unique().tolist())

    if anexar_al_historico and dataset_base_historico is not None:
        meses_nuevos = set(df_recibos["Mes"].unique().tolist())
        rec_comb = pd.concat(
            [
                dataset_base_historico["df_recibos"][~dataset_base_historico["df_recibos"]["Mes"].isin(meses_nuevos)],
                df_recibos,
            ],
            ignore_index=True,
        )
        res_comb = pd.concat(
            [
                dataset_base_historico["df_resumen"][COLUMNAS_RESUMEN][
                    ~dataset_base_historico["df_resumen"]["Mes"].isin(meses_nuevos)
                ],
                df_resumen[COLUMNAS_RESUMEN],
            ],
            ignore_index=True,
        )
        pic_comb = pd.concat(
            [
                dataset_base_historico["df_picos"][COLUMNAS_PICOS][
                    ~dataset_base_historico["df_picos"]["Mes"].isin(meses_nuevos)
                ],
                df_picos[COLUMNAS_PICOS],
            ],
            ignore_index=True,
        )
        map_comb = pd.concat([dataset_base_historico["df_mapeo"], df_mapeo], ignore_index=True).drop_duplicates(
            subset=["codigo_csv"]
        )
        cat_comb = pd.concat([dataset_base_historico["df_catalogo"], df_catalogo], ignore_index=True).drop_duplicates()
        meta = dict(dataset_base_historico["meta"])
        meta["origen"] = f"Historico ampliado ({rec_comb['Mes'].min()} a {rec_comb['Mes'].max()})"
        meta["es_historico"] = True
        if notas_extra_unifilar and notas_extra_unifilar not in meta.get("notas_infraestructura", ""):
            meta["notas_infraestructura"] = f"{meta.get('notas_infraestructura', '')} {notas_extra_unifilar}".strip()
        return _enriquecer_dataset(rec_comb, res_comb, pic_comb, map_comb, cat_comb, meta)

    meses_lista = sorted(df_recibos["Mes"].unique().tolist())
    periodo_txt = meses_lista[0] if len(meses_lista) == 1 else f"{meses_lista[0]} a {meses_lista[-1]}"
    base_notas = (
        f"Datos cargados dinamicamente para {nombre_sede} ({periodo_txt}). "
        "Analisis basado exclusivamente en los archivos subidos por la gerencia."
    )
    if notas_extra_unifilar:
        base_notas = f"{base_notas} {notas_extra_unifilar}"

    meta = {
        "nombre_sede": nombre_sede.strip() or "Sede Cargada Dinamicamente",
        "suministro": "Carga dinamica del usuario",
        "origen": f"Carga dinamica ({periodo_txt})",
        "es_historico": False,
        "incluye_unifilar_salaverry": False,
        "notas_infraestructura": base_notas,
    }
    return _enriquecer_dataset(df_recibos, df_resumen, df_picos, df_mapeo, df_catalogo, meta)


def generar_escenario_nuevo_mes(
    dataset_historico: dict[str, Any] | None = None,
    anexar_al_historico: bool = False,
) -> dict[str, Any]:
    """
    Crea un escenario sintetico realista para Octubre 2026 (Oechsle Salaverry)
    mostrando el impacto tras calibrar el banco de condensadores de TG-TR2 y
    escalonar climatizacion en Hora Punta, listo para demo en vivo de 1 clic.
    """
    mes_nuevo = "2026-10"
    df_recibo_oct = pd.DataFrame(
        [
            {
                "Mes": mes_nuevo,
                "Energia_HP_MWh": 48.920,
                "Energia_HFP_MWh": 161.480,
                "Energia_Total_MWh": 210.40,
                "Tarifa_Energia_USD_MWh": 42.50,
                "Demanda_Max_HP_kW": 512.30,
                "Demanda_Max_HFP_kW": 625.10,
                "Potencia_Coincidente_kW": 488.00,
                "Fecha_Pico_Coincidente": "17/10/2026 19:00",
                "Multa_Reactiva_Soles_sin_IGV": 0.00,
                "Peaje_Principal_Soles_sin_IGV": 17222.01,
                "Total_USD_con_IGV": 14285.40,
                "Total_Soles_con_IGV": 49120.30,
            }
        ],
        columns=COLUMNAS_RECIBOS,
    )

    if dataset_historico is not None:
        base_set = dataset_historico["df_resumen"][
            dataset_historico["df_resumen"]["Mes"] == "2026-09"
        ][COLUMNAS_RESUMEN].copy()
        base_set["Mes"] = mes_nuevo

        # Simular mejoras operativas reales en Octubre 2026:
        # 1) Reduccion de reactiva en TG-TR2 (banco de 220.8 kVAR calibrado)
        mask_hvac = base_set["Tablero"].str.contains("TG-TR2", na=False)
        base_set.loc[mask_hvac, "kVArh_total"] = (base_set.loc[mask_hvac, "kVArh_total"] * 0.22).round(2)

        # 2) Escalonamiento del 12% en Hora Punta en climatizacion
        mask_hp_hvac = mask_hvac & base_set["Hora_num"].between(18, 22)
        base_set.loc[mask_hp_hvac, "kWh_total"] = (base_set.loc[mask_hp_hvac, "kWh_total"] * 0.88).round(2)
        base_set.loc[mask_hp_hvac, "kW_promedio"] = (base_set.loc[mask_hp_hvac, "kW_promedio"] * 0.88).round(2)
        base_set.loc[mask_hp_hvac, "kW_maximo"] = (base_set.loc[mask_hp_hvac, "kW_maximo"] * 0.87).round(2)

        # 3) Control de apagado nocturno en iluminacion (reduccion del 45% en franja fantasma)
        mask_noche_alum = base_set["Punto de Medicion"].str.contains("TD-A", na=False) & (
            base_set["Franja"].str.contains("Fantasma", na=False)
        )
        base_set.loc[mask_noche_alum, "kWh_total"] = (base_set.loc[mask_noche_alum, "kWh_total"] * 0.55).round(2)
        base_set.loc[mask_noche_alum, "kW_promedio"] = (base_set.loc[mask_noche_alum, "kW_promedio"] * 0.55).round(2)

        base_picos = dataset_historico["df_picos"][
            dataset_historico["df_picos"]["Mes"] == "2026-09"
        ][COLUMNAS_PICOS].copy()
        base_picos["Mes"] = mes_nuevo
        base_picos["Fecha"] = base_picos["Fecha"].str.replace("2026-09", "2026-10", regex=False)
        mask_p_hvac = base_picos["Tablero"].str.contains("TG-TR2", na=False)
        base_picos.loc[mask_p_hvac, "Potencia activa total"] = (
            base_picos.loc[mask_p_hvac, "Potencia activa total"] * 0.87
        ).round(2)

        df_mapeo = dataset_historico["df_mapeo"].copy()
        df_catalogo = dataset_historico["df_catalogo"].copy()

        if anexar_al_historico:
            return ensamblar_dataset_dinamico(
                nombre_sede="Tiendas Peruanas S.A. - Oechsle Salaverry",
                df_recibos=df_recibo_oct,
                df_resumen=base_set,
                df_picos=base_picos,
                df_catalogo=df_catalogo,
                df_mapeo=df_mapeo,
                dataset_base_historico=dataset_historico,
                anexar_al_historico=True,
            )

        meta = {
            "nombre_sede": "Oechsle Salaverry - Simulacion Post-Optimizacion",
            "suministro": "2624580 (Chavarria 220 kV)",
            "origen": "Simulacion en vivo (Octubre 2026)",
            "es_historico": False,
            "incluye_unifilar_salaverry": True,
            "notas_infraestructura": (
                "Escenario Octubre 2026 tras renegociacion tarifaria con Kallpa (US$ 42.50/MWh), "
                "mantenimiento del banco de 220.8 kVAR en TG-TR2 (multa reactiva reducida a S/ 0.00), "
                "escalonamiento de climatizacion en Hora Punta (-12%) y control nocturno de iluminacion."
            ),
        }
        return _enriquecer_dataset(df_recibo_oct, base_set, base_picos, df_mapeo, df_catalogo, meta)

    df_res, df_picos, df_cat = construir_telemetria_desde_recibo(df_recibo_oct)
    df_map = procesar_mapeo_unifilar(None, None, df_res["Punto de Medicion"].unique().tolist())
    return ensamblar_dataset_dinamico(
        nombre_sede="Oechsle Salaverry - Simulacion Octubre 2026",
        df_recibos=df_recibo_oct,
        df_resumen=df_res,
        df_picos=df_picos,
        df_catalogo=df_cat,
        df_mapeo=df_map,
        anexar_al_historico=False,
    )
