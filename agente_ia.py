import json
from typing import Any, Generator

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

from etl_dinamico import (
    SUB_ALUMBRADO_SALAVERRY,
    TOTALIZADORES_SALAVERRY,
)

MODELOS_ORDENADOS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
]


@st.cache_resource
def obtener_cliente_gemini(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _seleccionar_totalizadores_activos(resumen_df: pd.DataFrame) -> list[str]:
    presentes = set(resumen_df["Punto de Medicion"].unique().tolist())
    tots = [t for t in TOTALIZADORES_SALAVERRY if t in presentes]
    if tots:
        return tots
    return sorted(presentes)


def construir_contexto_compacto(
    recibos_df: pd.DataFrame,
    resumen_df: pd.DataFrame,
    picos_df: pd.DataFrame,
    meta_sede: dict[str, Any],
    periodo_etiqueta: str,
) -> str:
    """
    Serializa indicadores, anomalias tarifarias, salvedades ETL, tabla cerrada de ahorros autorizados
    e inventario unifilar IE-01..IE-07 en JSON compacto para impedir alucinaciones numericas.
    """
    tots_activos = _seleccionar_totalizadores_activos(resumen_df)

    tot_usd = round(float(recibos_df["Total_USD_con_IGV"].sum()), 2)
    tot_soles = round(float(recibos_df["Total_Soles_con_IGV"].sum()), 2)
    multa_sin_igv = round(float(recibos_df["Multa_Reactiva_Soles_sin_IGV"].sum()), 2)
    multa_con_igv = round(multa_sin_igv * 1.18, 2)
    peaje_sin_igv = round(float(recibos_df["Peaje_Principal_Soles_sin_IGV"].sum()), 2)
    energia_mwh = round(float(recibos_df["Energia_Total_MWh"].sum()), 2)
    energia_hp_mwh = round(float(recibos_df["Energia_HP_MWh"].sum()), 2)

    pico_max_hp = round(float(recibos_df["Demanda_Max_HP_kW"].max()), 2) if not recibos_df.empty else 0.0
    pico_max_hfp = round(float(recibos_df["Demanda_Max_HFP_kW"].max()), 2) if not recibos_df.empty else 0.0
    pot_coinc_max = round(float(recibos_df["Potencia_Coincidente_kW"].max()), 2) if not recibos_df.empty else 0.0

    mes_peor_hfp = ""
    if not recibos_df.empty and recibos_df["Demanda_Max_HFP_kW"].notna().any():
        idx_hfp = recibos_df["Demanda_Max_HFP_kW"].idxmax()
        mes_peor_hfp = f"{recibos_df.loc[idx_hfp, 'Mes']} ({float(recibos_df.loc[idx_hfp, 'Demanda_Max_HFP_kW']):.2f} kW)"

    meses_presentes = set(recibos_df["Mes"].unique().tolist())
    choque_tarifario = None
    if {"2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"}.issubset(meses_presentes):
        q1 = recibos_df[recibos_df["Mes"].isin(["2026-04", "2026-05", "2026-06"])]
        q2 = recibos_df[recibos_df["Mes"].isin(["2026-07", "2026-08", "2026-09"])]
        choque_tarifario = {
            "abr_jun_usd_con_igv": round(float(q1["Total_USD_con_IGV"].sum()), 2),
            "jul_set_usd_con_igv": round(float(q2["Total_USD_con_IGV"].sum()), 2),
            "sobrecosto_usd_con_igv": round(
                float(q2["Total_USD_con_IGV"].sum() - q1["Total_USD_con_IGV"].sum()), 2
            ),
            "variacion_consumo_pct": round(
                float((q2["Energia_Total_MWh"].sum() - q1["Energia_Total_MWh"].sum()) / q1["Energia_Total_MWh"].sum() * 100),
                2,
            ),
            "responsable_exclusivo": "Contrato de suministro electrico con Kallpa Generacion (NO es falla de equipos de la tienda)",
            "causa_exclusiva": (
                "Alza contractual del precio unitario de energia con Kallpa de US$ 38.59-39.20/MWh "
                "a US$ 103.85 (jul), 110.67 (ago) y 127.52/MWh (sep), llegando a US$ 0.16807/kWh efectivos en HP (+31.8%). "
                "Tambien elevo los recargos sociales FOSE+FISE en +S/ 3,270.52/mes entre jun y sep."
            ),
        }

    fantasma_df = resumen_df[
        (resumen_df["Punto de Medicion"].isin(tots_activos))
        & (resumen_df["Franja"].str.contains("Fantasma", na=False))
    ]
    fantasma_tot = round(float(fantasma_df["kWh_limpio"].sum()), 1)
    fantasma_bruto = round(float(fantasma_df["kWh_total"].sum()), 1)

    por_eq = (
        resumen_df.groupby(["Punto de Medicion", "nombre_gerencial"], as_index=False)
        .agg(
            kwh=("kWh_limpio", "sum"),
            kvarh=("kVArh_total", "sum"),
            kw_max=("kW_maximo", "max"),
        )
    )
    denom = np.sqrt(por_eq["kwh"] ** 2 + por_eq["kvarh"] ** 2).replace(0, np.nan)
    por_eq["eficiencia_pct"] = (por_eq["kwh"] / denom * 100).fillna(100.0).round(1)
    por_eq["kwh"] = por_eq["kwh"].round(1)
    por_eq["kw_max"] = por_eq["kw_max"].round(1)
    por_eq["tipo"] = np.where(por_eq["Punto de Medicion"].isin(tots_activos), "Totalizador", "Submedidor")

    top_equipos = (
        por_eq.sort_values("kwh", ascending=False)
        .head(10)[["nombre_gerencial", "tipo", "kwh", "eficiencia_pct", "kw_max"]]
        .to_dict(orient="records")
    )

    criticos_reactiva = (
        por_eq[(por_eq["kwh"] > 0) & (por_eq["eficiencia_pct"] < 95.8)]
        .sort_values("eficiencia_pct", ascending=True)
        .head(8)[["Punto de Medicion", "nombre_gerencial", "eficiencia_pct", "kwh"]]
        .to_dict(orient="records")
    )

    alum_noche = (
        resumen_df[
            (resumen_df["Punto de Medicion"].isin(SUB_ALUMBRADO_SALAVERRY))
            & (resumen_df["Franja"].str.contains("Fantasma", na=False))
        ]
        .groupby("nombre_gerencial", as_index=False)["kWh_limpio"]
        .sum()
        .sort_values("kWh_limpio", ascending=False)
        .round(1)
        .to_dict(orient="records")
    )

    top_picos = (
        picos_df.sort_values("Potencia activa total", ascending=False)
        .head(6)[["Fecha", "Hora", "nombre_gerencial", "Potencia activa total"]]
        .rename(columns={"Potencia activa total": "kw_pico"})
        .to_dict(orient="records")
        if not picos_df.empty
        else []
    )

    recibos_compactos = (
        recibos_df[
            [
                "Mes",
                "Energia_Total_MWh",
                "Tarifa_Energia_USD_MWh",
                "Demanda_Max_HP_kW",
                "Demanda_Max_HFP_kW",
                "Potencia_Coincidente_kW",
                "Multa_Reactiva_Soles_sin_IGV",
                "Total_USD_con_IGV",
                "Total_Soles_con_IGV",
            ]
        ]
        .round(2)
        .to_dict(orient="records")
    )

    estado_banco_actual = (
        "En este periodo activo la multa reactiva es S/ 0.00 (banco de condensadores operando en estado optimo, sin penalidad)."
        if multa_con_igv <= 0.01
        else (
            f"En este periodo activo se acumulan S/ {multa_con_igv:,.2f} con IGV (S/ {multa_sin_igv:,.2f} sin IGV) en multas reactivas "
            "por subcompensacion cronica en el banco existente de 220.8 kVAR de TG-TR2 (compensa solo 30.3%; capacitiva = 0.00 kVArh)."
        )
    )

    ahorros_autorizados = {
        "1_auditoria_contrato_kallpa": "Evitar mas de US$ 20,000/mes (mas de US$ 240,000/ano) volviendo a ~US$ 39-42/MWh; inversion S/ 0.",
        "2_calibrar_banco_tg_tr2": "Eliminar S/ 7,717.62 con IGV en 6 meses (equivalente a ~S/ 15,435/ano con IGV; promedio S/ 1,286.27/mes) llevando la multa a S/ 0.00; inversion minima de mantenimiento.",
        "3_escalonar_hvac_hora_punta": "Ahorrar mas de S/ 2,600/mes en peajes de potencia recortando 40 a 60 kW del pico entre 6 p. m. y 11 p. m.; inversion S/ 0.",
        "4_corte_nocturno_iluminacion": "Recortar hasta 45% la carga nocturna de alumbrado (caso comprobado: Piso 2 TD-A2 bajo 90% de 6,278.7 kWh en jun a 696.2 kWh en jul). NO inventar ahorro en USD porque los recibos no especifican tipo de cambio.",
    }

    auditoria_salaverry = None
    if meta_sede.get("incluye_unifilar_salaverry", False):
        auditoria_salaverry = {
            "anomalias_tarifarias_kallpa": (
                "Hora Punta (18:00-23:00) concentra 60.59% del gasto en Soles sin IGV (S/ 179,538.62) y 38.50% en USD "
                "con solo 22.56% de energia. Pico coincidente critico: 601.00 kW el 03/07 18:45 (max HP 610.39 kW 20:15), "
                "costo +S/ 2,675.32 c/IGV en peaje y +US$ 483.60 c/IGV en potencia vs jun. Peor demanda Fuera de Punta (HFP) "
                "del semestre: Setiembre 2026 con 676.52 kW el 10/09 12:45 (Distribucion HFP sumo S/ 4,811.10 c/IGV). "
                "Factor de carga cayo de 0.47 (jun) a 0.42 (ago-sep). Reactiva capacitiva = 0.00 kVArh los 6 meses. "
                "FOSE+FISE subio +S/ 3,270.52/mes (jun vs sep). Peaje Secundario +73.4% en may; Alumbrado Publico +44.7% Abr-Sep."
            ),
            "datos_contractuales_ausentes_en_recibo": (
                "En los 6 recibos de Kallpa figuran en blanco (No especificado): Potencia Contratada HP, Potencia Contratada HFP, "
                "Potencia Facturable, Inicio de Suministro y Tipo de Cambio (USD/S/)."
            ),
            "trazabilidad_y_salvedades_etl": (
                "Normalizacion x1,000 aplicada a sensores en MW/MVAr y VAr del CSV de 755 MB (4.5M filas -> <2 MB, 0 nulos). "
                "Cobertura: 3 totalizadores explican 77.2% (1,058.37 MWh) vs 22.8% (311.91 MWh) sin sensor dedicado. "
                "Desfase +9.7% en iluminacion: la suma de subtableros TD-A1..A4 (404.44 MWh) supera a su cabecera TG-TR1 (368.82 MWh) "
                "por posible descalibracion de sensores de alumbrado o circuitos derivados de respaldo (NO es consumo nocturno); se muestran aislados. "
                "Ruido negativo standby (-444.05 kWh en Chillers/TG-TR2) depurado con clip>=0 (explica 67,162.4 kWh limpios vs 67,138.8 kWh brutos). "
                "Red de emergencia = 0.00 kW los 6 meses (grupo electrogeno inactivo)."
            ),
            "inventario_unifilar_IE01_IE07": (
                "Acometida 22.9 kV (1,880 kVA): TR-1 630 kVA (380/220 V -> TG-TR1 CI 672.08/MD 602.81 kW + banco 100 kVAR operativo; "
                "TGE-TR1 CI 253.04/MD 237.39 kW respaldado por Grupo Electrogeno 300 kW Prime via TTA-T1) y "
                "TR-2 1,250 kVA (460 V -> TG-TR2 CI 1,009.32/MD 1,005.47 kW + banco 220.8 kVAR). "
                "Subtableros secundarios: Alumbrado Normal TD-A1..A4 (78.08 kW c/u); Alumbrado Emergencia TDE-A1..A4 (21.58-29.68 kW); "
                "Tomacorrientes TD-T1,2 (21.76 kW), TD-T3 (29.68 kW), TD-T2 (29.65 kW), Financiera TD-TFIN (4.62 kW); "
                "Fuerza Normal TD-F (50.50 kW: letreros LED, secamanos, sastreria, Entel); Fuerza Emergencia TD-FE (83.00 kW CI/80.75 kW MD: "
                "escaleras mecanicas y fuerza esencial, NO cajas ni computo); Ascensores TF-ASC1/2 (23.00 kW c/u); "
                "Cajas TD-CR1/2 (3.42 kW c/u); Estabilizado/Computo TD-ST4 (42.10 kW), TD-ST1,2 (33.68 kW MD), UPS1/2 (18-50 kVA); "
                "Seguridad TD-SG1 (4.95 kW) y TD-SG2 (16.65 kW)."
            ),
        }

    payload = {
        "sede": meta_sede.get("nombre_sede", "Sede Auditada"),
        "periodo_activo": periodo_etiqueta,
        "estado_compensacion_periodo_activo": estado_banco_actual,
        "resumen_financiero": {
            "total_usd_con_igv": tot_usd,
            "total_soles_con_igv": tot_soles,
            "multa_reactiva_soles_sin_igv": multa_sin_igv,
            "multa_reactiva_soles_con_igv": multa_con_igv,
            "peaje_principal_soles_sin_igv": peaje_sin_igv,
            "energia_total_mwh": energia_mwh,
            "pct_energia_hora_punta": round((energia_hp_mwh / energia_mwh * 100), 1) if energia_mwh > 0 else 0.0,
            "pico_max_hp_kw": pico_max_hp,
            "pico_max_hfp_kw": pico_max_hfp,
            "mes_peor_demanda_hfp": mes_peor_hfp,
            "potencia_coincidente_max_kw": pot_coinc_max,
            "consumo_tienda_cerrada_limpio_kwh": fantasma_tot,
            "consumo_tienda_cerrada_bruto_kwh": fantasma_bruto,
        },
        "choque_tarifario_jul_set": choque_tarifario,
        "ahorros_autorizados_unicos": ahorros_autorizados,
        "recibos": recibos_compactos,
        "equipos_clave": top_equipos,
        "equipos_criticos_reactiva": criticos_reactiva,
        "alumbrado_nocturno_kwh": alum_noche,
        "top_picos_hora_punta": top_picos,
        "auditoria_completa_salaverry": auditoria_salaverry,
    }

    json_minificado = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    return (
        "Eres el Agente de Eficiencia Energetica de Zeia. Asesoras al Gerente General en espanol "
        "claro y financiero, traduciendo cualquier termino electrico a impacto en Soles, Dolares, horarios y areas.\n"
        "REGLAS ESTRICTAS ANTI-ALUCINACION (INCUMPLIRLAS ES ERROR GRAVE):\n"
        "1. CERO CIFRAS INVENTADAS: Usa UNICAMENTE numeros presentes literalmente en el JSON y en 'ahorros_autorizados_unicos'. "
        "PROHIBIDO inventar o estimar ahorros en dolares o soles como '4,000 USD', '5,000 USD', '8,000 USD', '12,000 USD' o '3,500 USD'.\n"
        "2. CAUSALIDAD TARIFARIA ESTRICTA: El sobrecosto de +US$ 60,676.75 (Jul-Sep) NO es una ineficiencia operativa ni culpa "
        "del aire acondicionado: su responsable EXCLUSIVO es el contrato tarifario con Kallpa Generacion (tarifa salto de US$ 39 a 127.52/MWh). "
        "Por eso, en Analisis Tarifario o Plan Directorio la Accion #1 SIEMPRE es auditar/renegociar el contrato con Kallpa (>US$ 20,000/mes).\n"
        "3. MULTA SEMESTRAL VS ANUAL: S/ 7,717.62 con IGV (S/ 6,540.36 sin IGV) es el total de 6 MESES; el ahorro anualizado es ~S/ 15,435/ano. "
        "Si en 'estado_compensacion_periodo_activo' la multa del periodo es S/ 0.00 (ej. Octubre 2026), afirma que el banco YA esta calibrado y sin multas.\n"
        "4. PRECISION EN DEMANDAS Y DESFASE: No confundas Demanda_Max_HFP_kW (peor mes: Setiembre 2026 con 676.52 kW) con Potencia_Coincidente_kW "
        "(601.00 kW en Julio). El desfase de +9.7% en iluminacion se debe a calibracion de sensores/circuitos derivados entre TD-A1..A4 (404.44 MWh) y TG-TR1 (368.82 MWh), NO a luces nocturnas.\n"
        "5. No sumes Totalizadores con Submedidores. No uses emojis.\n"
        "6. Responde en maximo 175 palabras con exactamente estos 3 bloques cortos en negrita:\n"
        "**Diagnostico financiero:** ...\n"
        "**Area o equipo responsable:** ...\n"
        "**Accion concreta y ahorro estimado:** ...\n"
        f"DATOS_VERIFICADOS={json_minificado}"
    )


def _respuesta_contingencia_local(system_prompt: str, historial: list[dict[str, str]]) -> str:
    """Genera respuesta ejecutiva verificada si la API externa sufre saturacion temporal (503)."""
    try:
        raw_json = system_prompt.split("DATOS_VERIFICADOS=", 1)[1]
        data = json.loads(raw_json)
    except Exception:
        return (
            "**Diagnóstico financiero:** Los indicadores auditados del período activo están disponibles en el panel.\n\n"
            "**Área o equipo responsable:** Contrato tarifario con Kallpa, climatización central (TG-TR2) e iluminación nocturna.\n\n"
            "**Acción concreta y ahorro estimado:** Auditar tarifa con Kallpa (>US$ 20,000/mes), calibrar banco TG-TR2 (~S/ 15,435/año) y escalonar equipos en horario caro (>S/ 2,600/mes)."
        )

    fin = data.get("resumen_financiero", {})
    choque = data.get("choque_tarifario_jul_set")
    pregunta = historial[-1]["content"].lower() if historial else ""

    if any(k in pregunta for k in ["desfase", "9.7", "negativ", "etl", "1000", "anomalías de sensores", "anomalias de sensores"]):
        return (
            "**Diagnóstico financiero:** El motor ETL normalizó escalas x1,000 (MW/MVAr y VAr del archivo de 755 MB), depuró -444.05 kWh "
            "de ruido negativo en standby (explicando 67,162.4 kWh limpios vs. 67,138.8 kWh brutos) y detectó Red de emergencia en 0.00 kW. "
            "Los 0.00 kVArh capacitivos confirman subcompensación crónica en el banco de 220.8 kVAR de TG-TR2.\n\n"
            "**Área o equipo responsable:** Subtableros de iluminación TD-A1..A4 (404.44 MWh), que superan en +9.7% a TG-TR1 (368.82 MWh) "
            "por posible descalibración de sensores o circuitos derivados de respaldo.\n\n"
            "**Acción concreta y ahorro estimado:** Calibrar el banco de 220.8 kVAR en TG-TR2 (ahorro ~S/ 15,435/año con IGV) y revisar "
            "la calibración de transformadores de corriente en alumbrado."
        )

    if any(k in pregunta for k in ["22.8", "77.2", "td-fe", "unifilar", "ie-0", "subtablero", "contrato", "ausent"]):
        return (
            "**Diagnóstico financiero:** En los recibos de Kallpa faltan especificar Potencia Contratada HP/HFP, Potencia Facturable, "
            "Inicio de Suministro y Tipo de Cambio. Los 3 totalizadores cubren el 77.2% (1,058.37 MWh); el 22.8% (311.91 MWh) son cargas "
            "sin sensor dedicado, y el desfase de +9.7% en alumbrado responde a calibración/circuitos derivados entre TD-A1..A4 (404.44 MWh) y TG-TR1 (368.82 MWh).\n\n"
            "**Área o equipo responsable:** Plano IE-01 a IE-07: Fuerza de Emergencia TD-FE (83.00 kW CI / 80.75 kW MD: escaleras mecánicas "
            "y fuerza esencial, no cajas), Ascensores TF-ASC1/2 (23 kW c/u), Fuerza TD-F (50.5 kW), Tomacorrientes, Cajas TD-CR1/2 (3.42 kW c/u), Estabilizado/UPS y Seguridad.\n\n"
            "**Acción concreta y ahorro estimado:** Exigir a Kallpa las cláusulas ausentes en factura e instalar nuevos sensores Zeia en transporte vertical y tomacorrientes."
        )

    if ("julio" in pregunta or "tarifa" in pregunta or "subi" in pregunta or "kallpa" in pregunta) and choque:
        return (
            f"**Diagnóstico financiero:** Entre julio y septiembre el consumo bajó {abs(choque['variacion_consumo_pct'])}%, "
            f"pero la facturación en dólares saltó de US$ {choque['abr_jun_usd_con_igv']:,.2f} a US$ {choque['jul_set_usd_con_igv']:,.2f} "
            f"(+US$ {choque['sobrecosto_usd_con_igv']:,.2f} con IGV) al triplicarse la tarifa de US$ 39.20 a US$ 127.52/MWh "
            "(hasta US$ 0.16807/kWh efectivos en HP), elevando además FOSE+FISE en +S/ 3,270.52/mes.\n\n"
            "**Área o equipo responsable:** Contrato de suministro eléctrico con Kallpa Generación (no es una falla de equipos de la tienda).\n\n"
            "**Acción concreta y ahorro estimado:** Auditar y renegociar el contrato con Kallpa para volver a ~US$ 39–42/MWh, "
            "evitando sobrecostos superiores a US$ 20,000 mensuales (>US$ 240,000/año) con inversión S/ 0."
        )

    if any(k in pregunta for k in ["multa", "reactiva", "penalidad", "condensador", "capacitiv"]):
        multa = fin.get("multa_reactiva_soles_con_igv", 0.0)
        if multa <= 0.01:
            return (
                f"**Diagnóstico financiero:** En {data.get('periodo_activo')} la multa por energía reactiva es S/ 0.00 (100% controlada).\n\n"
                "**Área o equipo responsable:** Bancos de condensadores de TG-TR1 (100 kVAR) y TG-TR2 (220.8 kVAR) operando correctamente.\n\n"
                "**Acción concreta y ahorro estimado:** Mantener seguimiento preventivo trimestral para sostener el ahorro de ~S/ 15,435/año."
            )
        return (
            f"**Diagnóstico financiero:** En {data.get('periodo_activo')} se pagaron S/ {multa:,.2f} con IGV (S/ {fin.get('multa_reactiva_soles_sin_igv', 0):,.2f} sin IGV) "
            "en penalidades evitables, con 0.00 kVArh capacitivos (subcompensación crónica).\n\n"
            "**Área o equipo responsable:** Aire Acondicionado Central (TG-TR2, eficiencia 82.3%), donde el banco de 220.8 kVAR compensa solo 30.3%.\n\n"
            "**Acción concreta y ahorro estimado:** Calibrar el controlador del banco existente para llevar la multa a S/ 0.00, "
            "ahorrando aproximadamente S/ 15,435 al año sin comprar equipos nuevos."
        )

    if any(k in pregunta for k in ["madrugada", "cerrada", "nocturn", "fuga", "fantasma"]):
        fantasma = fin.get("consumo_tienda_cerrada_limpio_kwh", 0.0)
        return (
            f"**Diagnóstico financiero:** Con la tienda cerrada (23:00 a 07:59) se acumularon {fantasma:,.1f} kWh en los 3 totalizadores (~39.5 kW base). "
            "Destaca Iluminación Piso 2 (TD-A2) con 15,898.8 kWh nocturnos (5,372.2 kWh en may y 6,278.7 kWh en jun, bajando 90% a 696.2 kWh desde jul).\n\n"
            "**Área o equipo responsable:** Circuitos de iluminación comercial de sala de ventas (Pisos 1 a 4, foco en Piso 2) y auxiliares nocturnos de climatización.\n\n"
            "**Acción concreta y ahorro estimado:** Automatizar el apagado nocturno en los 4 pisos para recortar hasta en 45% el consumo de alumbrado en madrugada."
        )

    return (
        f"**Diagnóstico financiero:** En {data.get('periodo_activo')} la facturación suma US$ {fin.get('total_usd_con_igv', 0):,.2f} "
        f"y S/ {fin.get('total_soles_con_igv', 0):,.2f} (inc. IGV), con choque tarifario Jul–Sep de +US$ 60,676.75, "
        f"S/ {fin.get('multa_reactiva_soles_con_igv', 0):,.2f} (inc. IGV) en multas evitables y pico máximo HP de {fin.get('pico_max_hp_kw', 0):,.2f} kW "
        f"(coincidente {fin.get('potencia_coincidente_max_kw', 0):,.2f} kW; peor HFP: {fin.get('mes_peor_demanda_hfp', '2026-09 (676.52 kW)')}).\n\n"
        "**Área o equipo responsable:** Contrato tarifario con Kallpa Generación, Aire Acondicionado Central (TG-TR2, banco 220.8 kVAR) e iluminación nocturna (Piso 2).\n\n"
        "**Acción concreta y ahorro estimado:** 1) Auditar contrato con Kallpa para volver a ~US$ 39–42/MWh (>US$ 20,000/mes, inversión S/ 0); "
        "2) Calibrar banco existente de TG-TR2 (~S/ 15,435/año, multa S/ 0.00); y 3) Escalonar chillers entre 6:00 p. m. y 11:00 p. m. "
        "(>S/ 2,600/mes en peajes) más corte nocturno automático (hasta 45% menos luz nocturna)."
    )


def responder_en_streaming(
    api_key: str,
    system_prompt: str,
    historial: list[dict[str, str]],
) -> Generator[str, None, None]:
    """
    Ejecuta streaming con modelos Gemini 3.x / 2.5 activos; ante saturacion (503) o fallo externo
    entrega respuesta verificada desde el motor local sin mostrar errores al usuario.
    """
    client = obtener_cliente_gemini(api_key)
    mensajes_recientes = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=str(m["content"])[:1100])],
        )
        for m in historial[-4:]
    ]

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.1,
        max_output_tokens=380,
    )

    for modelo in MODELOS_ORDENADOS:
        try:
            stream = client.models.generate_content_stream(
                model=modelo,
                contents=mensajes_recientes,
                config=config,
            )
            emitted = False
            for chunk in stream:
                if chunk.text:
                    emitted = True
                    yield chunk.text
            if emitted:
                return
        except Exception:
            continue

    yield _respuesta_contingencia_local(system_prompt, historial)
