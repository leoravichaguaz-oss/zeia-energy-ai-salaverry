import io
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agente_ia import construir_contexto_compacto, responder_en_streaming
from etl_dinamico import (
    SUB_ALUMBRADO_SALAVERRY,
    SUB_HVAC_SALAVERRY,
    TOTALIZADORES_SALAVERRY,
    cargar_dataset_historico,
    ensamblar_dataset_dinamico,
    extraer_recibo_pdf,
    generar_escenario_nuevo_mes,
    procesar_mapeo_unifilar,
    procesar_telemetria_csv,
    resumir_subtableros_unifilar,
)

# ==========================================
# 1. CONFIGURACIÓN GENERAL Y UTILIDADES UI
# ==========================================
st.set_page_config(
    page_title="Zeia Energy AI | Plataforma de Eficiencia Energética B2B",
    layout="wide",
    initial_sidebar_state="expanded",
)

ZEIA_DARK_PALETTE = ["#38BDF8", "#10B981", "#818CF8", "#F59E0B", "#22D3EE", "#A78BFA"]

# Barra de herramientas Plotly restaurada (descarga PNG, zoom, pan, autoscale, casita y pantalla completa)
PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
}

MESES_ES = {
    "01": "Ene",
    "02": "Feb",
    "03": "Mar",
    "04": "Abr",
    "05": "May",
    "06": "Jun",
    "07": "Jul",
    "08": "Ago",
    "09": "Sep",
    "10": "Oct",
    "11": "Nov",
    "12": "Dic",
}

NOMBRES_CORTOS_EQUIPOS = {
    "Totalizador General Tienda Normal": "TG-TR1 · Tienda Normal",
    "Totalizador General Energía Respaldo/Emergencia": "TGE-TR1 · Respaldo/Emerg.",
    "Totalizador General Aire Acondicionado": "TG-TR2 · Climatización",
    "Aire Acondicionado Central - Equipo Principal 1": "Chiller 1 (Principal)",
    "Aire Acondicionado Central - Equipo Principal 2": "Chiller 2 (Principal)",
    "Bombas Secundarias de Agua Helada (Climatización)": "Bombas Secundarias (BAHS)",
    "Bombas Primarias de Agua Helada (Climatización)": "Bombas Primarias (BAHP)",
    "Manejadoras de Aire Zona Ventas 1": "UMAs 1 · Zona Ventas",
    "Manejadoras de Aire Zona Ventas 2": "UMAs 2 · Zona Ventas",
    "Equipos Auxiliares de Aire Acondicionado": "Auxiliares AA (SUBTD)",
    "Ventilación y Extracción Mecánica": "Ventilación Mecánica (TF-VM)",
    "Fuerza de Emergencia (Escaleras Mecánicas y Esencial)": "TD-FE · Fuerza Emergencia",
    "Iluminación Sala de Ventas - Piso 1": "Piso 1",
    "Iluminación Sala de Ventas - Piso 2": "Piso 2",
    "Iluminación Sala de Ventas - Piso 3": "Piso 3",
    "Iluminación Sala de Ventas - Piso 4": "Piso 4",
}


def formatear_mes_es(mes_str: str) -> str:
    texto = str(mes_str).strip()
    if len(texto) >= 7 and "-" in texto:
        anio, mes = texto.split("-")[:2]
        return f"{MESES_ES.get(mes, mes)} {anio}"
    return texto


def formatear_mes_corto(mes_str: str) -> str:
    texto = str(mes_str).strip()
    if len(texto) >= 7 and "-" in texto:
        anio, mes = texto.split("-")[:2]
        return f"{MESES_ES.get(mes, mes)} {anio[-2:]}"
    return texto


def render_html(bloque_html: str) -> None:
    """Colapsa saltos e indentaciones para impedir que Markdown convierta HTML en bloque de código."""
    limpio = " ".join(bloque_html.split())
    st.markdown(limpio, unsafe_allow_html=True)


def normalizar_etiquetas_unifilar(dataset_obj: dict) -> dict:
    """Corrige en memoria la etiqueta de TD-FE acorde al plano As Built IE-06 (Fuerza de Emergencia)."""
    etiqueta_correcta = "Fuerza de Emergencia (Escaleras Mecánicas y Esencial)"
    for clave in ("df_resumen", "df_picos"):
        df_tmp = dataset_obj.get(clave)
        if df_tmp is not None and "Punto de Medicion" in df_tmp.columns and "nombre_gerencial" in df_tmp.columns:
            mask_tdfe = df_tmp["Punto de Medicion"].astype(str).str.strip() == "Tablero TD-FE"
            if mask_tdfe.any():
                df_tmp.loc[mask_tdfe, "nombre_gerencial"] = etiqueta_correcta
    df_map = dataset_obj.get("df_mapeo")
    if df_map is not None and "codigo_csv" in df_map.columns and "nombre_gerencial" in df_map.columns:
        mask_map = df_map["codigo_csv"].astype(str).str.strip() == "Tablero TD-FE"
        if mask_map.any():
            df_map.loc[mask_map, "nombre_gerencial"] = etiqueta_correcta
    return dataset_obj


# ==========================================
# 2. SISTEMA DE DISEÑO CSS (DARK MODE SAAS LINEAR/ZEIA)
# ==========================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F8FAFC;
}

h1, h2, h3, .zeia-title, .kpi-value, .section-title, .brand-wordmark {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
}

/* Eliminar borde plomo transparente al recargar con atajo R */
[data-testid="stAppViewContainer"]:focus,
[data-testid="stAppViewContainer"]:focus-visible,
[data-testid="stMain"]:focus,
[data-testid="stMain"]:focus-visible,
.main:focus,
.main:focus-visible,
section:focus,
section:focus-visible,
div:focus {
    outline: none !important;
}

.stApp {
    background: radial-gradient(circle at 12% 0%, rgba(6, 182, 212, 0.10) 0%, rgba(7, 11, 20, 0) 38%),
                radial-gradient(circle at 88% 4%, rgba(16, 185, 129, 0.08) 0%, rgba(7, 11, 20, 0) 35%),
                #070B14;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1380px;
}

/* Ocultar marca de prototipo Streamlit (Deploy, menú hamburguesa, anclas y footer) */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stStatusWidget"],
a.header-anchor, [data-testid="stHeaderActionElements"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

/* Sidebar ejecutiva oscura */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1120 0%, #070B14 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.1rem;
}

.sidebar-brand {
    padding: 16px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.14) 0%, rgba(16, 185, 129, 0.10) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    box-shadow: 0 8px 24px -6px rgba(0, 0, 0, 0.45);
    margin-bottom: 14px;
}
.brand-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}
.brand-left {
    display: flex;
    align-items: center;
    gap: 10px;
}
.brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #06B6D4 0%, #10B981 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 18px rgba(6, 182, 212, 0.45);
    flex-shrink: 0;
}
.brand-wordmark {
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #FFFFFF;
    line-height: 1.1;
}
.brand-tier {
    font-size: 0.64rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(6, 182, 212, 0.16);
    color: #67E8F9;
    border: 1px solid rgba(103, 232, 249, 0.35);
    white-space: nowrap;
    flex-shrink: 0;
}
.brand-tagline {
    font-size: 0.75rem;
    color: #CBD5E1;
    margin-top: 9px;
    line-height: 1.35;
}

.sidebar-panel {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    padding: 13px 14px;
    margin-bottom: 12px;
}
.sidebar-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 7px;
}
.sidebar-sede-name {
    font-size: 0.88rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.35;
}
.sidebar-meta-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    font-size: 0.78rem;
    color: #94A3B8;
    padding: 6px 0;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.15);
}
.sidebar-meta-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}
.sidebar-meta-val {
    font-weight: 600;
    color: #F1F5F9;
    text-align: right;
}

/* Hero Banner estilo Linear / Control Room */
.zeia-hero {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(12, 34, 56, 0.92) 55%, rgba(6, 52, 62, 0.88) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 18px 40px -15px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 18px;
}
.zeia-eyebrow {
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 6px;
}
.zeia-title {
    font-size: clamp(1.38rem, 2.2vw, 1.88rem);
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.2;
}
.zeia-subtitle {
    font-size: 0.87rem;
    color: #CBD5E1;
    margin-top: 6px;
}
.hero-right {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 9px;
}
@media (max-width: 768px) {
    .hero-right { align-items: flex-start; }
    .zeia-hero { padding: 18px 18px; }
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.14);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.35);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    white-space: nowrap;
}
.hero-badge-cyan {
    background: rgba(6, 182, 212, 0.16);
    color: #67E8F9;
    border-color: rgba(56, 189, 248, 0.40);
}
.hero-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 8px #10B981;
    display: inline-block;
}
.hero-dot-cyan {
    background: #38BDF8;
    box-shadow: 0 0 8px #38BDF8;
}
.hero-microstats {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    font-size: 0.77rem;
    color: #94A3B8;
}
.hero-microstats strong {
    color: #F8FAFC;
    font-weight: 600;
}

/* Cuadrícula simétrica de 4 tarjetas KPI */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    align-items: stretch;
    margin-bottom: 22px;
}
@media (max-width: 1080px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
    .kpi-grid { grid-template-columns: 1fr; }
}
.kpi-card {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(11, 17, 32, 0.96) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 10px 28px -10px rgba(0, 0, 0, 0.55);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #06B6D4, #10B981);
}
.kpi-card.kpi-warn::before {
    background: linear-gradient(90deg, #F59E0B, #FBBF24);
}
.kpi-card.kpi-alert::before {
    background: linear-gradient(90deg, #F43F5E, #FB7185);
}
.kpi-card.kpi-mint::before {
    background: linear-gradient(90deg, #10B981, #34D399);
}
.kpi-label {
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 10px;
}
.kpi-value {
    font-size: clamp(1.22rem, 1.55vw, 1.54rem);
    font-weight: 800;
    color: #FFFFFF;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    line-height: 1.2;
    letter-spacing: -0.02em;
}
.kpi-footer {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 12px;
    font-size: 0.77rem;
    color: #94A3B8;
}

.badge-cyan {
    background: rgba(6, 182, 212, 0.16);
    color: #67E8F9;
    border: 1px solid rgba(56, 189, 248, 0.30);
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.71rem;
    white-space: nowrap;
}
.badge-mint {
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border: 1px solid rgba(52, 211, 153, 0.32);
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.71rem;
    white-space: nowrap;
}
.badge-coral {
    background: rgba(244, 63, 94, 0.16);
    color: #FDA4AF;
    border: 1px solid rgba(251, 113, 133, 0.35);
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.71rem;
    white-space: nowrap;
}
.badge-amber {
    background: rgba(245, 158, 11, 0.16);
    color: #FCD34D;
    border: 1px solid rgba(251, 191, 36, 0.35);
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.71rem;
    white-space: nowrap;
}

/* Pestañas tipo barra de comandos Linear */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15, 23, 42, 0.85);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    gap: 6px;
    margin-bottom: 16px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 9px 16px;
    font-weight: 600;
    font-size: 0.84rem;
    color: #94A3B8;
    background-color: transparent;
    border: none !important;
    transition: all 0.16s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC;
    background-color: rgba(148, 163, 184, 0.10);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.22) 0%, rgba(16, 185, 129, 0.18) 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(56, 189, 248, 0.38) !important;
    box-shadow: 0 2px 10px rgba(6, 182, 212, 0.18);
}

/* Paneles con borde y efecto glass */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 30px -12px rgba(0, 0, 0, 0.55);
    padding: 6px 8px;
}

.section-title {
    font-size: 1.01rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.2rem 0 0.35rem 0;
    letter-spacing: -0.015em;
}
.section-desc {
    font-size: 0.80rem;
    color: #94A3B8;
    margin-bottom: 0.8rem;
}

/* Tarjetas de Decisiones Prioritarias */
.insight-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 15px;
    margin: 10px 0 20px 0;
}
@media (max-width: 980px) {
    .insight-grid { grid-template-columns: 1fr; }
}
.insight-card {
    background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(11, 17, 32, 0.96) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-top: 3px solid #38BDF8;
    border-radius: 13px;
    padding: 17px 19px;
    box-shadow: 0 10px 25px -10px rgba(0, 0, 0, 0.5);
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.insight-card.critical {
    border-top-color: #F43F5E;
    background: linear-gradient(180deg, rgba(244, 63, 94, 0.08) 0%, rgba(11, 17, 32, 0.96) 45%);
}
.insight-card.savings {
    border-top-color: #10B981;
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.08) 0%, rgba(11, 17, 32, 0.96) 45%);
}
.insight-tag {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #38BDF8;
}
.insight-card.critical .insight-tag { color: #FB7185; }
.insight-card.savings  .insight-tag { color: #34D399; }
.insight-title {
    font-size: 0.93rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.35;
}
.insight-body {
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.55;
}

/* Fichas de auditoría técnica en desplegable */
.audit-note {
    background: rgba(11, 17, 32, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-left: 3px solid #06B6D4;
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 10px;
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.52;
}
.audit-note strong {
    color: #F8FAFC;
}

/* Botones secundarios y cuadrícula 2x2 de prompts */
.stButton > button {
    background-color: rgba(15, 23, 42, 0.92);
    color: #F1F5F9;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    padding: 12px 15px;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 46px;
    transition: all 0.16s ease;
}
.stButton > button p,
.stButton > button div,
.stButton > button span {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    word-break: break-word !important;
    font-size: 0.83rem !important;
    line-height: 1.42 !important;
    text-align: left !important;
}
.stButton > button:hover {
    border-color: #38BDF8;
    color: #FFFFFF;
    background-color: rgba(6, 182, 212, 0.14);
    box-shadow: 0 0 18px rgba(6, 182, 212, 0.18);
}

/* Botones primarios y de formulario */
.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button,
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: linear-gradient(135deg, #06B6D4 0%, #10B981 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 11px 18px !important;
    justify-content: center !important;
    text-align: center !important;
    box-shadow: 0 8px 22px -4px rgba(6, 182, 212, 0.45) !important;
}
.stButton > button[kind="primary"] p,
[data-testid="stFormSubmitButton"] > button p {
    font-weight: 700 !important;
    text-align: center !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.06);
    transform: translateY(-1px);
}

.prompt-cat {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #38BDF8;
    margin-top: 4px;
    margin-bottom: 5px;
    padding-left: 2px;
}

/* Chat corporativo */
div[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #06B6D4 0%, #10B981 100%) !important;
    color: #FFFFFF !important;
}
[data-testid="stChatMessageAvatarUser"] {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
}

/* File uploader con borde cian */
[data-testid="stFileUploaderDropzone"] {
    background-color: rgba(15, 23, 42, 0.65) !important;
    border: 1.5px dashed rgba(56, 189, 248, 0.40) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background-color: rgba(6, 182, 212, 0.08) !important;
    border-color: #38BDF8 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


def estilizar_plotly(fig: go.Figure, alto: int = 365, margen_top: int = 44) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=alto,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=11.5),
        margin=dict(l=14, r=20, t=margen_top, b=36),
        hoverlabel=dict(
            bgcolor="#0B1120",
            bordercolor="#38BDF8",
            font=dict(family="Inter, sans-serif", size=12, color="#F8FAFC"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=10.5, color="#CBD5E1"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color="#94A3B8", size=10.5),
        title_font=dict(color="#CBD5E1", size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color="#94A3B8", size=10.5),
        title_font=dict(color="#CBD5E1", size=11),
    )
    return fig


@st.cache_data
def _obtener_historico_cacheado():
    return normalizar_etiquetas_unifilar(cargar_dataset_historico())


# ==========================================
# 3. INICIALIZACIÓN DEL CONTRATO DE DATOS
# ==========================================
if "dataset_historico_ref" not in st.session_state:
    try:
        st.session_state["dataset_historico_ref"] = _obtener_historico_cacheado()
    except FileNotFoundError as exc:
        st.error(
            f"No se encontraron los archivos históricos en data_procesada/: {exc}. "
            "Verifique la ubicación de los 5 archivos CSV procesados."
        )
        st.stop()

if "dataset_activo" not in st.session_state:
    st.session_state["dataset_activo"] = st.session_state["dataset_historico_ref"]

dataset = normalizar_etiquetas_unifilar(st.session_state["dataset_activo"])

if "mensajes_chat" not in st.session_state:
    st.session_state["mensajes_chat"] = [
        {
            "role": "assistant",
            "content": (
                "Bienvenido al Asesor Energético de Zeia. Tengo integrados los recibos eléctricos, "
                "el mapa de infraestructura (IE-01 a IE-07) y los registros de sensores del período activo. "
                "Indique qué anomalías, costos o acciones de ahorro desea revisar."
            ),
        }
    ]

df_recibos = dataset["df_recibos"]
df_resumen = dataset["df_resumen"]
df_picos = dataset["df_picos"]
df_catalogo = dataset["df_catalogo"]
meta_sede = dataset["meta"]

# ==========================================
# 4. BARRA LATERAL EJECUTIVA
# ==========================================
with st.sidebar:
    render_html(
        """
        <div class="sidebar-brand">
            <div class="brand-top">
                <div class="brand-left">
                    <div class="brand-mark">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
                        </svg>
                    </div>
                    <div class="brand-wordmark">ZEIA</div>
                </div>
                <span class="brand-tier">B2B AI</span>
            </div>
            <div class="brand-tagline">Plataforma de Eficiencia Energética B2B</div>
        </div>
        """
    )

    meses_unicos = sorted(df_recibos["Mes"].unique().tolist())
    rango_legible = (
        f"{formatear_mes_es(meses_unicos[0])} – {formatear_mes_es(meses_unicos[-1])}"
        if len(meses_unicos) > 1
        else formatear_mes_es(meses_unicos[0])
    )
    rango_corto = (
        f"{MESES_ES.get(meses_unicos[0].split('-')[1], meses_unicos[0])}–"
        f"{MESES_ES.get(meses_unicos[-1].split('-')[1], meses_unicos[-1])} {meses_unicos[-1].split('-')[0]}"
        if len(meses_unicos) > 1 and "-" in meses_unicos[0]
        else rango_legible
    )

    render_html(
        f"""
        <div class="sidebar-panel">
            <div class="sidebar-label">Sede y Período Activo</div>
            <div class="sidebar-sede-name">{meta_sede['nombre_sede']}</div>
            <div style="font-size:0.76rem; color:#94A3B8; margin-top:4px;">{rango_legible}</div>
        </div>
        """
    )

    etiqueta_todos = f"Todos ({rango_corto})" if len(meses_unicos) > 1 else formatear_mes_es(meses_unicos[0])
    mapa_opciones_mes = {formatear_mes_es(m): m for m in meses_unicos}
    opciones_mes_ui = [etiqueta_todos] + list(mapa_opciones_mes.keys()) if len(meses_unicos) > 1 else list(mapa_opciones_mes.keys())
    seleccion_ui = st.selectbox("Filtro de período", opciones_mes_ui)

    if not meta_sede.get("es_historico", True) or len(meses_unicos) > 6:
        if st.button("Restaurar histórico Salaverry (Abr–Sep)", use_container_width=True):
            st.session_state["dataset_activo"] = st.session_state["dataset_historico_ref"]
            st.session_state["mensajes_chat"] = [
                {
                    "role": "assistant",
                    "content": (
                        "Contexto restaurado al histórico completo de Oechsle Salaverry (Abril – Septiembre 2026). "
                        "Puede consultar cualquier indicador o recomendación."
                    ),
                }
            ]
            st.rerun()

    render_html('<div class="sidebar-label" style="margin-top:14px;">Conexión de Agente IA</div>')

    api_key_secreta = ""
    try:
        api_key_secreta = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        api_key_secreta = os.getenv("GEMINI_API_KEY", "")

    if api_key_secreta:
        api_key = api_key_secreta
        render_html('<span class="badge-mint">Conectado · API Key de entorno</span>')
    else:
        api_key = st.text_input(
            "Gemini API Key (Google AI Studio)",
            type="password",
            placeholder="AIza...",
            help="Clave utilizada para el asesor conversacional y la extracción de recibos PDF.",
        )
        if api_key:
            render_html('<span class="badge-mint">Conectado · Lista para consultas</span>')
        else:
            render_html('<span class="badge-amber">Pendiente · Ingrese su clave API</span>')

    suministro_completo = str(meta_sede.get("suministro", "No especificado")).replace("Chavarria", "Chavarría")
    render_html(
        f"""
        <div class="sidebar-panel" style="margin-top:16px;">
            <div class="sidebar-label">Trazabilidad de Fuentes</div>
            <div class="sidebar-meta-row"><span>Meses auditados</span><span class="sidebar-meta-val">{len(meses_unicos)}</span></div>
            <div class="sidebar-meta-row"><span>Puntos de medición</span><span class="sidebar-meta-val">{df_catalogo['Punto de Medicion'].nunique()}</span></div>
            <div class="sidebar-meta-row"><span>Suministro</span><span class="sidebar-meta-val">{suministro_completo}</span></div>
        </div>
        """
    )

# Filtrar DataFrames según período seleccionado
if len(meses_unicos) > 1 and seleccion_ui == etiqueta_todos:
    rec_f = df_recibos.copy()
    res_f = df_resumen.copy()
    pic_f = df_picos.copy()
    periodo_etiqueta = rango_legible
else:
    mes_codigo = mapa_opciones_mes[seleccion_ui]
    rec_f = df_recibos[df_recibos["Mes"] == mes_codigo].copy()
    res_f = df_resumen[df_resumen["Mes"] == mes_codigo].copy()
    pic_f = df_picos[df_picos["Mes"] == mes_codigo].copy()
    periodo_etiqueta = seleccion_ui

# Separación estricta Totalizadores vs. Sub-medidores
puntos_presentes = set(res_f["Punto de Medicion"].unique().tolist())
totalizadores_activos = [t for t in TOTALIZADORES_SALAVERRY if t in puntos_presentes]
usa_arquitectura_salaverry = len(totalizadores_activos) > 0
if not usa_arquitectura_salaverry:
    totalizadores_activos = sorted(puntos_presentes)

sub_hvac_activos = [s for s in SUB_HVAC_SALAVERRY if s in puntos_presentes]
sub_alum_activos = [s for s in SUB_ALUMBRADO_SALAVERRY if s in puntos_presentes]

# ==========================================
# 5. HERO BANNER Y CUADRÍCULA KPI SIMÉTRICA
# ==========================================
origen_limpio = (
    meta_sede["origen"]
    .replace("Historico", "Histórico")
    .replace("Simulacion", "Simulación")
    .replace("dinamica", "dinámica")
    .replace("Setiembre", "Septiembre")
)
badge_cls = "hero-badge" if meta_sede.get("es_historico", False) else "hero-badge hero-badge-cyan"
dot_cls = "hero-dot" if meta_sede.get("es_historico", False) else "hero-dot hero-dot-cyan"
energia_mwh_f = float(rec_f["Energia_Total_MWh"].sum())

render_html(
    f"""
    <div class="zeia-hero">
        <div>
            <div class="zeia-eyebrow">Auditoría Energética y Gestión Tarifaria</div>
            <h1 class="zeia-title">{meta_sede['nombre_sede']}</h1>
            <div class="zeia-subtitle">
                Período analizado: <strong>{periodo_etiqueta}</strong> · Cruce de facturación eléctrica, diagrama unifilar y telemetría de sensores
            </div>
        </div>
        <div class="hero-right">
            <div class="{badge_cls}">
                <span class="{dot_cls}"></span>
                <span>{origen_limpio}</span>
            </div>
            <div class="hero-microstats">
                <span>Consumo facturado: <strong>{energia_mwh_f:,.1f} MWh</strong></span>
                <span>Sensores: <strong>{df_catalogo['Punto de Medicion'].nunique()} activos</strong></span>
            </div>
        </div>
    </div>
    """
)

tot_usd_f = float(rec_f["Total_USD_con_IGV"].sum())
tot_soles_f = float(rec_f["Total_Soles_con_IGV"].sum())
multa_con_igv_f = float(rec_f["Multa_Reactiva_Soles_sin_IGV"].sum() * 1.18)
pico_hp_f = float(rec_f["Demanda_Max_HP_kW"].max()) if not rec_f.empty else 0.0
tarifa_prom_f = float(rec_f["Tarifa_Energia_USD_MWh"].mean()) if not rec_f.empty else 0.0
fantasma_kwh_f = float(
    res_f[
        (res_f["Punto de Medicion"].isin(totalizadores_activos))
        & (res_f["Franja"].str.contains("Fantasma", na=False))
    ]["kWh_limpio"].sum()
)

meses_en_filtro = set(rec_f["Mes"].unique().tolist())
mostrar_choque_q2 = {"2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"}.issubset(meses_en_filtro)

if mostrar_choque_q2:
    q1_usd = float(rec_f[rec_f["Mes"].isin(["2026-04", "2026-05", "2026-06"])]["Total_USD_con_IGV"].sum())
    q2_usd = float(rec_f[rec_f["Mes"].isin(["2026-07", "2026-08", "2026-09"])]["Total_USD_con_IGV"].sum())
    kpi2_label = "Sobrecosto Tarifario (Jul–Sep)"
    kpi2_val = f"+US$ {q2_usd - q1_usd:,.0f}"
    kpi2_footer = '<span class="badge-amber">Tarifa x3</span><span>Con 6.7% menos consumo</span>'
    kpi2_clase = "kpi-card kpi-warn"
else:
    kpi2_label = "Pico en Hora Punta"
    kpi2_val = f"{pico_hp_f:,.1f} kW"
    kpi2_footer = f'<span class="badge-cyan">US$ {tarifa_prom_f:,.2f}/MWh</span><span>Tarifa media del período</span>'
    kpi2_clase = "kpi-card"

if multa_con_igv_f <= 0.01:
    kpi3_clase = "kpi-card kpi-mint"
    kpi3_footer = '<span class="badge-mint">Controlado</span><span>Sin penalidad reactiva</span>'
else:
    kpi3_clase = "kpi-card kpi-alert"
    kpi3_footer = '<span class="badge-coral">100% evitable</span><span>Revisar compensación</span>'

render_html(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div>
                <div class="kpi-label">Facturación Auditada (inc. IGV)</div>
                <div class="kpi-value">US$ {tot_usd_f:,.2f}</div>
            </div>
            <div class="kpi-footer">
                <span class="badge-cyan">+ S/ {tot_soles_f:,.2f}</span>
                <span>Peajes y cargos</span>
            </div>
        </div>
        <div class="{kpi2_clase}">
            <div>
                <div class="kpi-label">{kpi2_label}</div>
                <div class="kpi-value">{kpi2_val}</div>
            </div>
            <div class="kpi-footer">{kpi2_footer}</div>
        </div>
        <div class="{kpi3_clase}">
            <div>
                <div class="kpi-label">Multas por Reactiva (inc. IGV)</div>
                <div class="kpi-value">S/ {multa_con_igv_f:,.2f}</div>
            </div>
            <div class="kpi-footer">{kpi3_footer}</div>
        </div>
        <div class="kpi-card kpi-mint">
            <div>
                <div class="kpi-label">Consumo Tienda Cerrada (23h–08h)</div>
                <div class="kpi-value">{fantasma_kwh_f:,.0f} kWh</div>
            </div>
            <div class="kpi-footer">
                <span class="badge-mint">Carga base</span>
                <span>Totalizadores activos</span>
            </div>
        </div>
    </div>
    """
)

# ==========================================
# 6. PESTAÑAS PRINCIPALES (CERO EMOJIS)
# ==========================================
tab_resumen, tab_horarios, tab_infra, tab_chat, tab_carga = st.tabs(
    [
        "Resumen Ejecutivo",
        "Perfil Horario y Fugas",
        "Infraestructura y Equipos",
        "Asesor Energético",
        "Cargar Nuevo Período",
    ]
)

# ------------------------------------------
# TAB 1: RESUMEN EJECUTIVO
# ------------------------------------------
with tab_resumen:
    rec_plot = df_recibos.copy().sort_values("Mes").reset_index(drop=True)
    rec_plot["Mes_Corto"] = rec_plot["Mes"].apply(formatear_mes_corto)
    rec_plot["Mes_ES"] = rec_plot["Mes"].apply(formatear_mes_es)

    c_left, c_right = st.columns([1.45, 1])

    with c_left:
        with st.container(border=True):
            render_html('<div class="section-title">Consumo Físico (MWh) frente a Facturación en Dólares</div>')
            render_html('<div class="section-desc">Evolución mensual de energía activa consumida y monto facturado en generación</div>')

            max_usd = float(rec_plot["Total_USD_con_IGV"].max()) if not rec_plot.empty else 1000.0
            max_mwh = float(rec_plot["Energia_Total_MWh"].max()) if not rec_plot.empty else 100.0

            fig_fin = make_subplots(specs=[[{"secondary_y": True}]])
            fig_fin.add_trace(
                go.Bar(
                    x=rec_plot["Mes_Corto"],
                    y=rec_plot["Energia_Total_MWh"],
                    name="Energía Consumida (MWh)",
                    customdata=rec_plot["Mes_ES"],
                    marker=dict(color="rgba(56, 189, 248, 0.72)", line=dict(color="#38BDF8", width=1), cornerradius=6),
                    hovertemplate="%{customdata}<br>Consumo: %{y:,.2f} MWh<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_fin.add_trace(
                go.Scatter(
                    x=rec_plot["Mes_Corto"],
                    y=rec_plot["Total_USD_con_IGV"],
                    name="Facturación Generación (US$ inc. IGV)",
                    customdata=rec_plot["Mes_ES"],
                    mode="lines+markers+text",
                    text=[f"${v/1000:.1f}k" for v in rec_plot["Total_USD_con_IGV"]],
                    textposition="top center",
                    textfont=dict(size=10, color="#F8FAFC", family="Plus Jakarta Sans, sans-serif"),
                    cliponaxis=False,
                    line=dict(color="#10B981", width=3),
                    marker=dict(size=8.5, color="#070B14", line=dict(color="#10B981", width=2.5)),
                    hovertemplate="%{customdata}<br>Facturación: US$ %{y:,.2f}<extra></extra>",
                ),
                secondary_y=True,
            )
            estilizar_plotly(fig_fin, alto=375, margen_top=56)
            fig_fin.update_layout(margin=dict(l=14, r=48, t=56, b=36))
            fig_fin.update_xaxes(type="category", tickangle=0)
            fig_fin.update_yaxes(
                title_text="Energía (MWh)",
                range=[0, max_mwh * 1.28],
                fixedrange=True,
                secondary_y=False,
            )
            fig_fin.update_yaxes(
                title_text="Monto Facturado (US$)",
                range=[0, max_usd * 1.34],
                showgrid=False,
                fixedrange=True,
                secondary_y=True,
            )
            st.plotly_chart(fig_fin, use_container_width=True, config=PLOTLY_CONFIG)

    with c_right:
        with st.container(border=True):
            render_html('<div class="section-title">Penalidad Mensual por Energía Reactiva (S/ inc. IGV)</div>')
            render_html('<div class="section-desc">Sobrecosto mensual 100% evitable por subcompensación</div>')

            rec_m = rec_plot.copy()
            rec_m["Multa_IGV"] = (rec_m["Multa_Reactiva_Soles_sin_IGV"] * 1.18).round(2)
            colores_bar = ["#FB7185" if v > 0 else "#10B981" for v in rec_m["Multa_IGV"]]
            max_mul = float(rec_m["Multa_IGV"].max()) if not rec_m.empty else 100.0

            fig_mul = go.Figure(
                go.Bar(
                    x=rec_m["Mes_Corto"],
                    y=rec_m["Multa_IGV"],
                    customdata=rec_m["Mes_ES"],
                    marker=dict(color=colores_bar, cornerradius=6),
                    text=[f"S/ {v:,.0f}" for v in rec_m["Multa_IGV"]],
                    textposition="outside",
                    textfont=dict(size=10, color="#F8FAFC"),
                    cliponaxis=False,
                    hovertemplate="%{customdata}<br>Penalidad (inc. IGV): S/ %{y:,.2f}<extra></extra>",
                )
            )
            estilizar_plotly(fig_mul, alto=375, margen_top=36)
            fig_mul.update_layout(showlegend=False, margin=dict(l=14, r=18, t=36, b=36))
            fig_mul.update_xaxes(type="category", title_text="", tickangle=0)
            fig_mul.update_yaxes(title_text="Multa mensual (S/ inc. IGV)", range=[0, max(max_mul * 1.26, 100)])
            st.plotly_chart(fig_mul, use_container_width=True, config=PLOTLY_CONFIG)

    render_html('<div class="section-title" style="margin-top:0.5rem;">Decisiones Prioritarias para Gerencia General</div>')

    if mostrar_choque_q2:
        card1_html = f"""
        <div class="insight-card critical">
            <div class="insight-tag">Prioridad 1 · Contrato Tarifario</div>
            <div class="insight-title">Auditoría urgente con Kallpa (+US$ {q2_usd - q1_usd:,.2f} en 3 meses)</div>
            <div class="insight-body">
                Entre julio y septiembre el consumo descendió 6.7%, pero la tarifa saltó de US$ 39.20 a US$ 127.52/MWh
                (hasta US$ 0.168/kWh efectivos en Hora Punta), triplicando la factura en dólares y subiendo FOSE/FISE en +S/ 3,270/mes.
            </div>
        </div>
        """
    else:
        card1_html = f"""
        <div class="insight-card">
            <div class="insight-tag">Prioridad 1 · Balance Tarifario</div>
            <div class="insight-title">Resumen financiero de {periodo_etiqueta}</div>
            <div class="insight-body">
                Se facturaron {energia_mwh_f:,.2f} MWh a una tarifa promedio de US$ {tarifa_prom_f:,.2f}/MWh,
                acumulando US$ {tot_usd_f:,.2f} en generación y S/ {tot_soles_f:,.2f} en peajes y cargos regulados.
            </div>
        </div>
        """

    if multa_con_igv_f > 0.01:
        anual_multa = (multa_con_igv_f / max(len(rec_f), 1)) * 12.0
        card2_html = f"""
        <div class="insight-card savings">
            <div class="insight-tag">Prioridad 2 · Ahorro Inmediato</div>
            <div class="insight-title">Eliminar multas reactivas (ahorro: S/ {anual_multa:,.0f}/año)</div>
            <div class="insight-body">
                El período suma S/ {multa_con_igv_f:,.2f} (inc. IGV) en penalidades evitables con 0.00 kVArh capacitivos.
                Climatización cuenta con un banco instalado de 220.8 kVAR subcompensando; calibrarlo lleva el cobro a S/ 0.00 sin comprar equipo nuevo.
            </div>
        </div>
        """
    else:
        card2_html = """
        <div class="insight-card savings">
            <div class="insight-tag">Prioridad 2 · Compensación Óptima</div>
            <div class="insight-title">Sin penalidades por energía reactiva (S/ 0.00)</div>
            <div class="insight-body">
                El período analizado no presenta multas inductivas ni capacitivas, confirmando una correcta operación
                de los bancos de condensadores de la instalación eléctrica.
            </div>
        </div>
        """

    card3_html = f"""
    <div class="insight-card">
        <div class="insight-tag">Prioridad 3 · Gestión Operativa</div>
        <div class="insight-title">Controlar Hora Punta (18:00–23:00) y carga nocturna</div>
        <div class="insight-body">
            El pico máximo en horario caro alcanzó {pico_hp_f:,.2f} kW y la base con tienda cerrada sumó {fantasma_kwh_f:,.0f} kWh.
            Escalonar climatización en tarde-noche reduce peajes de potencia (>S/ 2,600/mes) y cortar luces nocturnas evita fugas.
        </div>
    </div>
    """

    render_html(f'<div class="insight-grid">{card1_html}{card2_html}{card3_html}</div>')

    with st.container(border=True):
        render_html('<div class="section-title">Tabla Comparativa de Recibos Facturados (Auditoría Completa)</div>')
        render_html('<div class="section-desc">Detalle integral de los 13 indicadores facturados por Kallpa con formato monetario</div>')

        tabla_exec = rec_f.sort_values("Mes").copy()
        tabla_exec_vista = pd.DataFrame(
            {
                "Mes": tabla_exec["Mes"].apply(formatear_mes_es),
                "Energía HP (MWh)": tabla_exec["Energia_HP_MWh"].map(lambda v: f"{v:,.3f}"),
                "Energía HFP (MWh)": tabla_exec["Energia_HFP_MWh"].map(lambda v: f"{v:,.3f}"),
                "Energía Total (MWh)": tabla_exec["Energia_Total_MWh"].map(lambda v: f"{v:,.2f}"),
                "Tarifa Energía (US$/MWh)": tabla_exec["Tarifa_Energia_USD_MWh"].map(lambda v: f"US$ {v:,.2f}"),
                "Demanda Máx. HP (kW)": tabla_exec["Demanda_Max_HP_kW"].map(lambda v: f"{v:,.2f}"),
                "Demanda Máx. HFP (kW)": tabla_exec["Demanda_Max_HFP_kW"].map(lambda v: f"{v:,.2f}"),
                "Potencia Coincidente (kW)": tabla_exec["Potencia_Coincidente_kW"].map(lambda v: f"{v:,.2f}"),
                "Fecha Pico Coincidente": tabla_exec["Fecha_Pico_Coincidente"],
                "Multa Reactiva sin IGV (S/)": tabla_exec["Multa_Reactiva_Soles_sin_IGV"].map(lambda v: f"S/ {v:,.2f}"),
                "Peaje Principal sin IGV (S/)": tabla_exec["Peaje_Principal_Soles_sin_IGV"].map(lambda v: f"S/ {v:,.2f}"),
                "Total USD (inc. IGV)": tabla_exec["Total_USD_con_IGV"].map(lambda v: f"US$ {v:,.2f}"),
                "Total Soles (inc. IGV)": tabla_exec["Total_Soles_con_IGV"].map(lambda v: f"S/ {v:,.2f}"),
            }
        )
        st.dataframe(tabla_exec_vista, use_container_width=True, hide_index=True)

# ------------------------------------------
# TAB 2: PERFIL HORARIO Y FUGAS
# ------------------------------------------
with tab_horarios:
    with st.container(border=True):
        render_html('<div class="section-title">Curva de Potencia Promedio por Hora del Día (00:00 – 23:00)</div>')
        render_html('<div class="section-desc">Potencia acumulada (apilada) de los totalizadores principales sin duplicación de sub-medidores</div>')

        hr_df = (
            res_f[res_f["Punto de Medicion"].isin(totalizadores_activos)]
            .groupby(["Hora_num", "nombre_gerencial"], as_index=False)["kW_promedio"]
            .mean()
        )
        max_apilado = float(hr_df.groupby("Hora_num")["kW_promedio"].sum().max()) if not hr_df.empty else 100.0
        techo_hr = max(max_apilado * 1.26, 100.0)

        fig_hr = px.area(
            hr_df,
            x="Hora_num",
            y="kW_promedio",
            color="nombre_gerencial",
            line_shape="spline",
            color_discrete_sequence=["#38BDF8", "#10B981", "#818CF8", "#F59E0B"],
            labels={
                "Hora_num": "Hora del día (00:00 – 23:00)",
                "kW_promedio": "Potencia acumulada (kW)",
                "nombre_gerencial": "",
            },
        )
        fig_hr.update_traces(hovertemplate="%{fullData.name}<br>Hora %{x}:00 · %{y:,.1f} kW<extra></extra>")
        fig_hr.add_shape(
            type="rect",
            x0=0,
            x1=7.5,
            y0=0,
            y1=techo_hr,
            xref="x",
            yref="y",
            fillcolor="rgba(56, 189, 248, 0.10)",
            line_width=0,
            layer="below",
        )
        fig_hr.add_shape(
            type="rect",
            x0=18,
            x1=22.9,
            y0=0,
            y1=techo_hr,
            xref="x",
            yref="y",
            fillcolor="rgba(244, 63, 94, 0.12)",
            line_width=0,
            layer="below",
        )
        fig_hr.add_annotation(
            x=3.75,
            y=techo_hr * 0.92,
            xref="x",
            yref="y",
            text="Cerrado (00h–08h)",
            showarrow=False,
            font=dict(size=9.5, color="#67E8F9", family="Plus Jakarta Sans, sans-serif"),
            bgcolor="rgba(15, 23, 42, 0.90)",
            bordercolor="rgba(56, 189, 248, 0.45)",
            borderwidth=1,
            borderpad=4,
        )
        fig_hr.add_annotation(
            x=19.8,
            y=techo_hr * 0.92,
            xref="x",
            yref="y",
            text="Hora Punta (18h–23h)",
            showarrow=False,
            font=dict(size=9.5, color="#FDA4AF", family="Plus Jakarta Sans, sans-serif"),
            bgcolor="rgba(15, 23, 42, 0.90)",
            bordercolor="rgba(251, 113, 133, 0.45)",
            borderwidth=1,
            borderpad=4,
        )
        estilizar_plotly(fig_hr, alto=435, margen_top=68)
        fig_hr.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.08,
                xanchor="left",
                x=0,
                title_text="",
            )
        )
        fig_hr.update_xaxes(dtick=2, range=[0, 23])
        fig_hr.update_yaxes(range=[0, techo_hr])
        st.plotly_chart(fig_hr, use_container_width=True, config=PLOTLY_CONFIG)

    col_h1, col_h2 = st.columns(2)

    with col_h1:
        with st.container(border=True):
            render_html('<div class="section-title">Distribución de Energía por Franja Horaria</div>')
            render_html('<div class="section-desc">Participación porcentual y volumen acumulado por bloque tarifario</div>')

            franja_df = (
                res_f[res_f["Punto de Medicion"].isin(totalizadores_activos)]
                .groupby("Franja", as_index=False)["kWh_limpio"]
                .sum()
            )
            mapa_franja = {
                "Fuera de Punta Operativo (08:00-17:59)": "Operativo (08h–18h)",
                "Hora Punta (18:00-22:59)": "Hora Punta (18h–23h)",
                "Tienda Cerrada / Consumo Fantasma (23:00-07:59)": "Cerrado (23h–08h)",
            }
            franja_df["Franja_ES"] = franja_df["Franja"].map(mapa_franja).fillna(franja_df["Franja"])
            total_fr = float(franja_df["kWh_limpio"].sum()) or 1.0
            franja_df["Pct"] = (franja_df["kWh_limpio"] / total_fr * 100).round(1)
            franja_df["Etiqueta"] = franja_df.apply(
                lambda r: f"{r['kWh_limpio']/1000:,.1f}k ({r['Pct']:.1f}%)", axis=1
            )
            franja_df = franja_df.sort_values("kWh_limpio", ascending=True)
            max_fr = float(franja_df["kWh_limpio"].max()) if not franja_df.empty else 100.0

            colores_fr = {
                "Operativo (08h–18h)": "#38BDF8",
                "Hora Punta (18h–23h)": "#FB7185",
                "Cerrado (23h–08h)": "#10B981",
            }
            fig_fr = go.Figure(
                go.Bar(
                    x=franja_df["kWh_limpio"],
                    y=franja_df["Franja_ES"],
                    orientation="h",
                    marker=dict(
                        color=[colores_fr.get(f, "#38BDF8") for f in franja_df["Franja_ES"]],
                        cornerradius=6,
                    ),
                    text=franja_df["Etiqueta"],
                    textposition="outside",
                    textfont=dict(size=10.5, color="#F8FAFC"),
                    cliponaxis=False,
                    hovertemplate="%{y}<br>Consumo: %{x:,.1f} kWh<extra></extra>",
                )
            )
            estilizar_plotly(fig_fr, alto=345, margen_top=22)
            fig_fr.update_layout(showlegend=False, margin=dict(l=12, r=92, t=22, b=36))
            fig_fr.update_xaxes(title_text="Energía acumulada (kWh)", range=[0, max_fr * 1.48])
            fig_fr.update_yaxes(title_text="", automargin=True)
            st.plotly_chart(fig_fr, use_container_width=True, config=PLOTLY_CONFIG)

    with col_h2:
        with st.container(border=True):
            if sub_alum_activos:
                render_html('<div class="section-title">Consumo Nocturno de Iluminación por Piso (23:00 – 07:59)</div>')
                render_html('<div class="section-desc">Evolución mensual de energía con tienda cerrada por nivel comercial</div>')

                alum_noche = (
                    df_resumen[
                        (df_resumen["Punto de Medicion"].isin(sub_alum_activos))
                        & (df_resumen["Franja"].str.contains("Fantasma", na=False))
                    ]
                    .groupby(["Mes", "nombre_gerencial"], as_index=False)["kWh_limpio"]
                    .sum()
                    .sort_values("Mes")
                )
                alum_noche["Mes_Corto"] = alum_noche["Mes"].apply(formatear_mes_corto)
                alum_noche["Piso"] = alum_noche["nombre_gerencial"].map(NOMBRES_CORTOS_EQUIPOS).fillna(alum_noche["nombre_gerencial"])

                fig_an = px.bar(
                    alum_noche,
                    x="Mes_Corto",
                    y="kWh_limpio",
                    color="Piso",
                    barmode="group",
                    custom_data=["nombre_gerencial"],
                    color_discrete_sequence=ZEIA_DARK_PALETTE,
                    labels={"kWh_limpio": "Energía nocturna (kWh)", "Mes_Corto": "", "Piso": ""},
                )
                fig_an.update_traces(
                    marker_cornerradius=4,
                    hovertemplate="%{customdata[0]}<br>%{x}: %{y:,.1f} kWh<extra></extra>",
                )
                estilizar_plotly(fig_an, alto=345, margen_top=58)
                fig_an.update_xaxes(type="category", tickangle=0)
                st.plotly_chart(fig_an, use_container_width=True, config=PLOTLY_CONFIG)
            else:
                render_html('<div class="section-title">Consumo en Horario Cerrado por Medidor</div>')
                render_html('<div class="section-desc">Principales cargas activas entre 23:00 y 07:59</div>')

                noc_gen = (
                    res_f[res_f["Franja"].str.contains("Fantasma", na=False)]
                    .groupby("nombre_gerencial", as_index=False)["kWh_limpio"]
                    .sum()
                    .sort_values("kWh_limpio", ascending=True)
                    .tail(8)
                )
                max_ng = float(noc_gen["kWh_limpio"].max()) if not noc_gen.empty else 100.0

                fig_ng = go.Figure(
                    go.Bar(
                        x=noc_gen["kWh_limpio"],
                        y=noc_gen["nombre_gerencial"],
                        orientation="h",
                        marker=dict(color="#38BDF8", cornerradius=6),
                        text=[f"{v:,.0f} kWh" for v in noc_gen["kWh_limpio"]],
                        textposition="outside",
                        textfont=dict(size=10.5, color="#F8FAFC"),
                        cliponaxis=False,
                        hovertemplate="%{y}<br>Consumo nocturno: %{x:,.1f} kWh<extra></extra>",
                    )
                )
                estilizar_plotly(fig_ng, alto=345, margen_top=22)
                fig_ng.update_layout(showlegend=False, margin=dict(l=12, r=82, t=22, b=36))
                fig_ng.update_xaxes(title_text="Energía nocturna (kWh)", range=[0, max_ng * 1.32])
                fig_ng.update_yaxes(automargin=True)
                st.plotly_chart(fig_ng, use_container_width=True, config=PLOTLY_CONFIG)

# ------------------------------------------
# TAB 3: INFRAESTRUCTURA Y EQUIPOS
# ------------------------------------------
with tab_infra:
    col_i1, col_i2 = st.columns([1.0, 1.12])

    with col_i1:
        with st.container(border=True):
            if sub_hvac_activos:
                render_html('<div class="section-title">Desglose Interno: Aire Acondicionado (TG-TR2)</div>')
                render_html('<div class="section-desc">Consumo acumulado por equipo del sistema de climatización</div>')
                df_eq_bar = (
                    res_f[res_f["Punto de Medicion"].isin(sub_hvac_activos)]
                    .groupby("nombre_gerencial", as_index=False)["kWh_limpio"]
                    .sum()
                    .sort_values("kWh_limpio", ascending=True)
                )
            else:
                render_html('<div class="section-title">Ranking de Consumo por Equipo o Tablero</div>')
                render_html('<div class="section-desc">Principales circuitos consumidores del período</div>')
                df_eq_bar = (
                    res_f.groupby("nombre_gerencial", as_index=False)["kWh_limpio"]
                    .sum()
                    .sort_values("kWh_limpio", ascending=True)
                    .tail(10)
                )

            df_eq_bar["Etiqueta_Y"] = df_eq_bar["nombre_gerencial"].map(NOMBRES_CORTOS_EQUIPOS).fillna(df_eq_bar["nombre_gerencial"])
            max_eq = float(df_eq_bar["kWh_limpio"].max()) if not df_eq_bar.empty else 100.0

            fig_eq = go.Figure(
                go.Bar(
                    x=df_eq_bar["kWh_limpio"],
                    y=df_eq_bar["Etiqueta_Y"],
                    customdata=df_eq_bar["nombre_gerencial"],
                    orientation="h",
                    marker=dict(color="#38BDF8", cornerradius=6),
                    text=[f"{v:,.0f}" for v in df_eq_bar["kWh_limpio"]],
                    textposition="outside",
                    textfont=dict(size=10.5, color="#F8FAFC"),
                    cliponaxis=False,
                    hovertemplate="%{customdata}<br>Consumo: %{x:,.1f} kWh<extra></extra>",
                )
            )
            estilizar_plotly(fig_eq, alto=435, margen_top=22)
            fig_eq.update_layout(showlegend=False, margin=dict(l=12, r=62, t=22, b=46))
            fig_eq.update_xaxes(title_text="Consumo acumulado (kWh)", range=[0, max_eq * 1.32])
            fig_eq.update_yaxes(title_text="", automargin=True)
            st.plotly_chart(fig_eq, use_container_width=True, config=PLOTLY_CONFIG)

    with col_i2:
        with st.container(border=True):
            render_html('<div class="section-title">Eficiencia Eléctrica por Tablero (Origen de Penalidades)</div>')
            render_html('<div class="section-desc">Equipos por debajo del umbral de 95.8% originan la multa reactiva</div>')

            puntos_salud = (
                totalizadores_activos
                + [p for p in ["Chiller 1", "Chiller 2", "TF-UMAS 1", "TF-UMAS 2", "TF-VM"] if p in puntos_presentes]
                if usa_arquitectura_salaverry
                else list(puntos_presentes)[:10]
            )
            salud = (
                res_f[res_f["Punto de Medicion"].isin(puntos_salud)]
                .groupby("nombre_gerencial", as_index=False)
                .agg(kWh=("kWh_limpio", "sum"), kVArh=("kVArh_total", "sum"))
            )
            denom_s = np.sqrt(salud["kWh"] ** 2 + salud["kVArh"] ** 2).replace(0, np.nan)
            salud["Eficiencia_%"] = (salud["kWh"] / denom_s * 100).fillna(100.0).round(1)
            salud["Estado"] = np.where(salud["Eficiencia_%"] >= 95.8, "Óptimo (Sin multa)", "Crítico (Genera multa)")
            salud["Etiqueta_Y"] = salud["nombre_gerencial"].map(NOMBRES_CORTOS_EQUIPOS).fillna(salud["nombre_gerencial"])
            salud = salud.sort_values("Eficiencia_%", ascending=True)

            fig_fp = px.bar(
                salud,
                x="Eficiencia_%",
                y="Etiqueta_Y",
                color="Estado",
                orientation="h",
                text=[f"{v:.1f}%" for v in salud["Eficiencia_%"]],
                custom_data=["nombre_gerencial"],
                color_discrete_map={
                    "Óptimo (Sin multa)": "#10B981",
                    "Crítico (Genera multa)": "#FB7185",
                },
                labels={"Eficiencia_%": "Eficiencia eléctrica (%)", "Etiqueta_Y": "", "Estado": ""},
            )
            fig_fp.update_traces(
                marker_cornerradius=6,
                textposition="outside",
                textfont=dict(size=10.5, color="#F8FAFC"),
                cliponaxis=False,
                hovertemplate="%{customdata[0]}<br>Eficiencia eléctrica: %{x:.1f}%<extra></extra>",
            )
            fig_fp.add_vline(
                x=95.8,
                line_dash="dash",
                line_width=1.6,
                line_color="#94A3B8",
            )
            fig_fp.add_annotation(
                x=95.8,
                y=1.03,
                xref="x",
                yref="paper",
                text="Umbral sin multa (95.8%)",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(size=10, color="#CBD5E1"),
                bgcolor="rgba(15, 23, 42, 0.92)",
                bordercolor="rgba(148, 163, 184, 0.35)",
                borderwidth=1,
                borderpad=4,
            )
            estilizar_plotly(fig_fp, alto=435, margen_top=88)
            fig_fp.update_layout(
                margin=dict(l=12, r=50, t=88, b=46),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.15,
                    xanchor="left",
                    x=0,
                    title_text="",
                ),
            )
            fig_fp.update_xaxes(range=[0, 124], title_text="Eficiencia eléctrica (%)")
            fig_fp.update_yaxes(automargin=True)
            st.plotly_chart(fig_fp, use_container_width=True, config=PLOTLY_CONFIG)

    if sub_alum_activos:
        with st.container(border=True):
            render_html('<div class="section-title">Desglose de Iluminación por Piso (Subtableros TD-A1 a TD-A4)</div>')
            render_html('<div class="section-desc">Consumo total acumulado por nivel de sala de ventas (vista aislada del totalizador TG-TR1)</div>')

            alum_tot = (
                res_f[res_f["Punto de Medicion"].isin(sub_alum_activos)]
                .groupby("nombre_gerencial", as_index=False)["kWh_limpio"]
                .sum()
                .sort_values("kWh_limpio", ascending=False)
            )
            alum_tot["Piso_Corto"] = alum_tot["nombre_gerencial"].map(NOMBRES_CORTOS_EQUIPOS).fillna(alum_tot["nombre_gerencial"])
            max_al = float(alum_tot["kWh_limpio"].max()) if not alum_tot.empty else 100.0

            fig_al = go.Figure(
                go.Bar(
                    x=alum_tot["Piso_Corto"],
                    y=alum_tot["kWh_limpio"],
                    customdata=alum_tot["nombre_gerencial"],
                    marker=dict(color="#10B981", cornerradius=6),
                    text=[f"{v/1000:,.1f}k kWh" for v in alum_tot["kWh_limpio"]],
                    textposition="outside",
                    textfont=dict(size=10.5, color="#F8FAFC"),
                    cliponaxis=False,
                    hovertemplate="%{customdata}<br>Consumo total: %{y:,.1f} kWh<extra></extra>",
                )
            )
            estilizar_plotly(fig_al, alto=320, margen_top=30)
            fig_al.update_layout(showlegend=False, margin=dict(l=14, r=18, t=30, b=36))
            fig_al.update_xaxes(tickangle=0, title_text="Nivel de Sala de Ventas")
            fig_al.update_yaxes(title_text="Energía total (kWh)", range=[0, max_al * 1.24])
            st.plotly_chart(fig_al, use_container_width=True, config=PLOTLY_CONFIG)

    with st.container(border=True):
        render_html('<div class="section-title">Auditoría de Picos Máximos en Hora Punta (18:00 – 22:59)</div>')
        render_html('<div class="section-desc">Eventos de mayor demanda instantánea registrados durante la franja de mayor costo</div>')

        if not pic_f.empty:
            vista_picos = pic_f.sort_values("Potencia activa total", ascending=False).head(15).copy()
            vista_picos = pd.DataFrame(
                {
                    "Mes": vista_picos["Mes"].apply(formatear_mes_es),
                    "Fecha": vista_picos["Fecha"],
                    "Hora": vista_picos["Hora"],
                    "Área o Equipo": vista_picos["nombre_gerencial"],
                    "Tablero (Plano)": vista_picos["tablero_unifilar"],
                    "Pico Máximo (kW)": vista_picos["Potencia activa total"].map(lambda v: f"{v:,.2f} kW"),
                }
            )
            st.dataframe(vista_picos, use_container_width=True, hide_index=True)
        else:
            st.info("No hay registros de picos en Hora Punta para el período seleccionado.")

    if meta_sede.get("incluye_unifilar_salaverry", False):
        st.write("")
        with st.expander("Trazabilidad Técnica, Anomalías Complementarias e Inventario Unifilar (IE-01 a IE-07)", expanded=False):
            sub_a, sub_b, sub_c = st.tabs(
                [
                    "Anomalías Tarifarias y Contrato",
                    "Salvedades ETL y Telemetría",
                    "Inventario Unifilar (IE-01 a IE-07)",
                ]
            )
            with sub_a:
                render_html(
                    """
                    <div class="audit-note"><strong>Choque Tarifario y Tarifa Efectiva en Hora Punta:</strong> Entre jul–sep el consumo cayó 6.71%, pero la tarifa impresa saltó de US$ 38.59–39.20/MWh a US$ 103.85 (jul), US$ 110.67 (ago) y US$ 127.52/MWh (sep), alcanzando US$ 0.16807/kWh efectivos en Hora Punta (+31.8% sobre la tarifa impresa) y elevando FOSE + FISE en +S/ 3,270.52/mes entre junio y septiembre.</div>
                    <div class="audit-note"><strong>Picos de Demanda y Factor de Carga:</strong> El pico coincidente de 601.00 kW (03/07 18:45; máx. HP 610.39 kW) sumó +S/ 2,675.32 c/IGV en peaje y +US$ 483.60 c/IGV en potencia vs. junio. En Fuera de Punta la demanda alcanzó 676.52 kW (10/09 12:45), activando Distribución HFP (S/ 4,811.10 c/IGV en el semestre). El factor de carga cayó de 0.47 a 0.42.</div>
                    <div class="audit-note"><strong>Subcompensación Crónica Comprobada:</strong> Kallpa registró 0.00 kVArh de reactiva capacitiva en los 6 meses, descartando sobrecompensación y probando que el banco instalado de 220.8 kVAR en TG-TR2 compensa solo el 30.3% de la demanda reactiva de Chillers, UMAs y TF-VM.</div>
                    <div class="audit-note"><strong>Datos Contractuales Ausentes en Recibos Kallpa:</strong> Potencia Contratada HP, Potencia Contratada HFP, Potencia Facturable, Inicio de Suministro y Tipo de Cambio (USD/S/) figuran como no especificados en los 6 recibos auditados.</div>
                    """
                )
            with sub_b:
                render_html(
                    """
                    <div class="audit-note"><strong>Normalización Automática de Escalas (Factor 1,000):</strong> El archivo crudo de 755 MB (4.5 millones de registros) mezclaba sensores en MW/MVAr (TG-TR2 y llaves generales) con subtableros en kW y VAr. El motor ETL estandarizó todas las unidades a kW/kVAr y comprimió la data a 5 tablas (< 2 MB, 0 valores nulos).</div>
                    <div class="audit-note"><strong>Balance de Cobertura (77.2% vs. 22.8%):</strong> Los 3 totalizadores monitoreados (TG-TR2 514.3 MWh, TG-TR1 368.8 MWh y TGE-TR1 175.3 MWh) cubren el 77.2% (1,058.37 MWh) del total facturado (1,370.28 MWh). El 22.8% restante (311.91 MWh) corresponde a subtableros sin sensor dedicado identificados en los planos IE-03 a IE-07.</div>
                    <div class="audit-note"><strong>Aislamiento de Desfase (+9.7%), Ruido Negativo y Sensor Inactivo:</strong> La suma de alumbrado TD-A1..A4 (404.44 MWh) supera en +9.7% a TG-TR1 (368.82 MWh), por lo que se presenta en gráfica aislada. Se depuraron -444.05 kWh de ruido negativo en standby de Chillers/TG-TR2 (-0.27 a -1.72 kWh/bloque; explica 67,162.4 kWh limpios frente a 67,138.8 kWh brutos nocturnos). Red de emergencia registró 0.00 kW los 6 meses (grupo electrógeno inactivo).</div>
                    """
                )
            with sub_c:
                df_unifilar_tabla = pd.DataFrame(
                    [
                        ("IE-02", "Acometida MT 22.9 kV", "1,880 kVA", "TR-1 (630 kVA, 380/220 V) + TR-2 (1,250 kVA, 460 V)"),
                        ("IE-02", "TG-TR1 (Tienda Normal)", "CI 672.08 / MD 602.81 kW", "Alumbrado, tomacorrientes, fuerza y banco 100 kVAR (operativo, 99.7%)"),
                        ("IE-02", "TGE-TR1 + TG-E + TTA-T1", "CI 253.04 / MD 237.39 kW", "Cargas esenciales 24/7 respaldadas por Grupo Electrógeno 300 kW Prime"),
                        ("IE-02", "TG-TR2 (Aire Acondicionado)", "CI 1,009.32 / MD 1,005.47 kW", "Chillers 1–2, UMAs 1–2, bombas, TF-VM y banco 220.8 kVAR (subcompensado)"),
                        ("IE-03 / IE-04", "TD-A1 a TD-A4 (Alumbrado Normal)", "78.08 kW c/u (4 pisos)", "Iluminación comercial de sala de ventas (Piso 1 al Piso 4)"),
                        ("IE-04", "TDE-A1 a TDE-A4 (Alumbrado Emerg.)", "21.58 a 29.68 kW", "Iluminación de emergencia por pisos y escaleras de servicio"),
                        ("IE-05", "TD-T1,2 / TD-T3 / TD-T2", "21.76 / 29.68 / 29.65 kW", "Tomacorrientes normales Pisos 1–2, Piso 3 y Piso 4 (sin sensor dedicado)"),
                        ("IE-06", "TD-F (Fuerza Normal)", "CI 50.50 / MD 50.50 kW", "Letreros luminosos, pantalla LED fachada, secamanos, sastrería y Entel"),
                        ("IE-06", "TD-FE (Fuerza Emergencia)", "CI 83.00 / MD 80.75 kW", "Escaleras mecánicas y fuerza esencial (no incluye cajas ni cómputo)"),
                        ("IE-06", "TF-ASC1 / TF-ASC2", "23.00 kW c/u", "Ascensores de pasajeros 1 y 2"),
                        ("IE-06", "TD-CR1 / TD-CR2 / TD-TFIN", "3.42 kW c/u / 4.62 kW", "Cajas registradoras Pisos 1–4 y área Financiera"),
                        ("IE-07", "TD-ST4 / TD-ST1,2 / TD-UPS1,2", "42.10 kW / 33.68 kW MD", "Sistema estabilizado de cómputo, racks y UPS (18 a 50 kVA)"),
                        ("IE-07", "TD-SG1 / TD-SG2", "4.95 kW / 16.65 kW", "Sistema de seguridad, CCTV y antenas antihurto"),
                    ],
                    columns=["Plano (AutoCAD)", "Tablero / Equipo", "Capacidad / Demanda", "Función y Estado en Auditoría"],
                )
                st.dataframe(df_unifilar_tabla, use_container_width=True, hide_index=True)

# ------------------------------------------
# TAB 4: ASESOR ENERGÉTICO (CUADRÍCULA 2x2)
# ------------------------------------------
with tab_chat:
    with st.container(border=True):
        col_ch_title, col_ch_btn = st.columns([4.8, 1.4])
        with col_ch_title:
            render_html('<div class="section-title">Consultoría Conversacional de Eficiencia Energética</div>')
            render_html(
                f'<div class="section-desc">Contexto sincronizado: <strong style="color:#F8FAFC;">{meta_sede["nombre_sede"]} ({periodo_etiqueta})</strong> · '
                "Respuestas ejecutivas basadas únicamente en datos verificados</div>"
            )
        with col_ch_btn:
            if st.button("Limpiar chat", use_container_width=True):
                st.session_state["mensajes_chat"] = [st.session_state["mensajes_chat"][0]]
                st.rerun()

        system_prompt_activo = construir_contexto_compacto(
            recibos_df=rec_f,
            resumen_df=res_f,
            picos_df=pic_f,
            meta_sede=meta_sede,
            periodo_etiqueta=periodo_etiqueta,
        )

        tarjetas_consulta = [
            (
                "Análisis Tarifario",
                "¿Por qué subió tanto la factura desde julio si la tienda redujo su consumo eléctrico?",
            ),
            (
                "Auditoría de Multas",
                "¿Qué equipo está generando las multas mensuales de energía reactiva y cómo lo corregimos?",
            ),
            (
                "Fugas Nocturnas",
                "¿Dónde estamos desperdiciando energía con la tienda cerrada durante la madrugada?",
            ),
            (
                "Plan Directorio",
                "Prepara un plan ejecutivo de 3 acciones concretas con mayor ahorro en Soles y Dólares.",
            ),
        ]

        consulta_disparada = None
        for fila_idx in range(0, 4, 2):
            col_q1, col_q2 = st.columns(2)
            for col_target, offset in [(col_q1, 0), (col_q2, 1)]:
                idx = fila_idx + offset
                categoria, pregunta_completa = tarjetas_consulta[idx]
                with col_target:
                    render_html(f'<div class="prompt-cat">{categoria}</div>')
                    if st.button(pregunta_completa, use_container_width=True, key=f"btn_sug_grid_{idx}"):
                        consulta_disparada = pregunta_completa

    st.write("")

    for mensaje in st.session_state["mensajes_chat"]:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])

    entrada_usuario = st.chat_input("Escriba su consulta sobre costos, horarios, equipos, plano unifilar o plan de ahorro...")
    if consulta_disparada:
        entrada_usuario = consulta_disparada

    if entrada_usuario:
        st.session_state["mensajes_chat"].append({"role": "user", "content": entrada_usuario})
        with st.chat_message("user"):
            st.markdown(entrada_usuario)

        with st.chat_message("assistant"):
            if not api_key:
                texto_resp = (
                    "Ingrese su Gemini API Key en la barra lateral izquierda para habilitar "
                    "las consultas en tiempo real sobre los datos del período activo."
                )
                st.warning(texto_resp)
            else:
                t_inicio = time.perf_counter()
                try:
                    texto_resp = st.write_stream(
                        responder_en_streaming(
                            api_key=api_key,
                            system_prompt=system_prompt_activo,
                            historial=st.session_state["mensajes_chat"],
                        )
                    )
                    duracion = time.perf_counter() - t_inicio
                    st.caption(f"Generado en {duracion:.2f} s · Datos verificados del período {periodo_etiqueta}")
                except Exception as err:
                    texto_resp = f"No se pudo completar la consulta con el servicio de IA: {err}"
                    st.error(texto_resp)

        st.session_state["mensajes_chat"].append({"role": "assistant", "content": texto_resp})

# ------------------------------------------
# TAB 5: CARGAR NUEVO PERÍODO / SEDE
# ------------------------------------------
with tab_carga:
    with st.container(border=True):
        render_html('<div class="section-title">Ingesta Dinámica de Nuevos Períodos o Sucursales</div>')
        render_html(
            '<div class="section-desc">Cargue el recibo eléctrico en PDF, la telemetría en CSV (.csv o .csv.gz) y opcionalmente '
            "el cuadro de cargas del diagrama unifilar para recalcular KPIs, gráficos y contexto del Agente IA.</div>"
        )

    st.write("")

    with st.container(border=True):
        col_sim1, col_sim2 = st.columns([2.2, 1])
        with col_sim1:
            render_html('<div class="section-title">Modo Simulación para Demo en Vivo (Octubre 2026)</div>')
            render_html(
                '<div class="section-desc">Genera un período realista de Octubre 2026 con tarifa renegociada, compensador de '
                "climatización calibrado (multa S/ 0.00) y escalonamiento en Hora Punta.</div>"
            )
            anexar_sim = st.checkbox(
                "Agregar Octubre 2026 al histórico de Abril–Septiembre (vista de 7 meses)",
                value=True,
                key="chk_anexar_sim",
            )
        with col_sim2:
            st.write("")
            st.write("")
            if st.button("Cargar Simulación Octubre 2026", type="primary", use_container_width=True):
                nuevo_ds = normalizar_etiquetas_unifilar(
                    generar_escenario_nuevo_mes(
                        dataset_historico=st.session_state["dataset_historico_ref"],
                        anexar_al_historico=anexar_sim,
                    )
                )
                st.session_state["dataset_activo"] = nuevo_ds
                st.session_state["mensajes_chat"] = [
                    {
                        "role": "assistant",
                        "content": (
                            f"Escenario cargado correctamente ({nuevo_ds['meta']['origen']}). "
                            "Todos los indicadores financieros, gráficos y el contexto del agente se han recalculado."
                        ),
                    }
                ]
                st.success("Dataset actualizado. Revise las pestañas de Resumen Ejecutivo y Asesor Energético.")
                st.rerun()

    st.write("")

    with st.form("form_ingesta_dinamica", clear_on_submit=False):
        render_html('<div class="section-title">Carga Personalizada de Archivos</div>')
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            nombre_sede_in = st.text_input(
                "Nombre de la sede o sucursal",
                value="Tiendas Peruanas S.A. - Nueva Sede / Período",
            )
        with col_f2:
            modo_integracion = st.radio(
                "Modo de integración",
                ["Analizar como período o sede independiente", "Anexar mes al histórico de Salaverry"],
                horizontal=True,
            )

        up_pdf = st.file_uploader(
            "1. Recibo eléctrico en PDF (Opcional si sube telemetría CSV)",
            type=["pdf"],
            help="Requiere API Key de Gemini activa para extracción estructurada automática.",
        )
        up_csv = st.file_uploader(
            "2. Telemetría de consumo (.csv o .csv.gz)",
            type=["csv", "gz"],
            help="Lectura por bloques de 100,000 filas con normalización automática de MW a kW.",
        )
        up_unifilar = st.file_uploader(
            "3. Mapeo de tableros o cuadro de cargas del diagrama unifilar (.xlsx o .csv — Opcional)",
            type=["xlsx", "xls", "csv"],
            help="Si no se adjunta, el sistema crea un mapeo automático 1:1 para evitar errores.",
        )

        ejecutar_carga = st.form_submit_button("Procesar archivos y actualizar plataforma", type="primary")

    if ejecutar_carga:
        if up_pdf is None and up_csv is None:
            st.error("Adjunte al menos un recibo PDF o un archivo CSV de telemetría para procesar.")
        else:
            try:
                with st.spinner("Ejecutando normalización ETL y actualizando el contrato de datos..."):
                    df_rec_nuevo = None
                    df_res_nuevo = None
                    df_pic_nuevo = None
                    df_cat_nuevo = None
                    df_map_nuevo = None

                    if up_pdf is not None:
                        df_rec_nuevo = extraer_recibo_pdf(up_pdf.read(), api_key=api_key)

                    if up_csv is not None:
                        mes_ref = str(df_rec_nuevo.iloc[0]["Mes"]) if df_rec_nuevo is not None else "2026-10"
                        df_res_nuevo, df_pic_nuevo, df_cat_nuevo = procesar_telemetria_csv(
                            up_csv,
                            filename=up_csv.name,
                            mes_fallback=mes_ref,
                        )

                    puntos_detectados = (
                        df_res_nuevo["Punto de Medicion"].unique().tolist()
                        if df_res_nuevo is not None
                        else ["Medidor Facturacion Principal"]
                    )

                    notas_unifilar_txt = ""
                    if up_unifilar is not None:
                        unifilar_bytes = up_unifilar.read()
                        df_map_nuevo = procesar_mapeo_unifilar(
                            io.BytesIO(unifilar_bytes),
                            filename=up_unifilar.name,
                            puntos_medicion=puntos_detectados,
                        )
                        notas_unifilar_txt = resumir_subtableros_unifilar(
                            unifilar_bytes,
                            filename=up_unifilar.name,
                        )
                    else:
                        df_map_nuevo = procesar_mapeo_unifilar(
                            None,
                            filename=None,
                            puntos_medicion=puntos_detectados,
                        )

                    dataset_nuevo = normalizar_etiquetas_unifilar(
                        ensamblar_dataset_dinamico(
                            nombre_sede=nombre_sede_in,
                            df_recibos=df_rec_nuevo,
                            df_resumen=df_res_nuevo,
                            df_picos=df_pic_nuevo,
                            df_catalogo=df_cat_nuevo,
                            df_mapeo=df_map_nuevo,
                            dataset_base_historico=st.session_state["dataset_historico_ref"],
                            anexar_al_historico=(modo_integracion == "Anexar mes al histórico de Salaverry"),
                            notas_extra_unifilar=notas_unifilar_txt,
                        )
                    )

                st.session_state["dataset_activo"] = dataset_nuevo
                st.session_state["mensajes_chat"] = [
                    {
                        "role": "assistant",
                        "content": (
                            f"Nuevos datos procesados para {dataset_nuevo['meta']['nombre_sede']} "
                            f"({dataset_nuevo['meta']['origen']}). Puede consultar ahora los nuevos "
                            "resultados, anomalías y recomendaciones de ahorro."
                        ),
                    }
                ]
                st.success("Carga completada. El panel y el Agente IA ya operan sobre el nuevo período.")
                st.rerun()
            except Exception as err:
                st.error(f"Error durante el procesamiento de archivos: {err}")
