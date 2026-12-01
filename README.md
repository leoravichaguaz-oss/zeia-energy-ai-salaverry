# Zeia Energy AI — Agente de Eficiencia Energética (HACK[CIS] UNI 2026)

> **Aplicación Web en Vivo:** [Abrir Plataforma Zeia Energy AI]https://zeia-energy-ai-salaverry-3tuvtbkezjabegt6sks7gk.streamlit.app/

Plataforma B2B SaaS de auditoría energética, gestión tarifaria y consultoría conversacional desarrollada para el reto de **Zeia** en **HACK[CIS] UNI 2026**, validada sobre el caso real de **Tiendas Peruanas S.A. — Oechsle Salaverry** (Suministro N.° 2624580, Punto de entrega: Chavarría 220 kV).

---

## 1. Problema y Propuesta de Valor

Las gerencias multisucursal pierden decenas de miles de dólares al año porque su información energética vive fragmentada en tres formatos incompatibles: recibos eléctricos complejos en PDF, planos unifilares en AutoCAD (DWG) y millones de registros de telemetría de sensores (CSV).

**Zeia Energy AI** integra automáticamente las tres fuentes y traduce variables de ingeniería eléctrica en decisiones financieras claras en **Soles (S/)** y **Dólares (US\$)** para un Gerente General sin conocimientos técnicos, soportando tanto el histórico de la sede como la carga dinámica de cualquier mes o sucursal nueva.

---

## 2. Hallazgos Verificados de la Auditoría (Abril – Septiembre 2026)

Sobre **1,370.28 MWh** facturados por Kallpa Generación (**US\$ 150,389.73 + S/ 343,947.24** con IGV incluido):

1. **Choque Tarifario en Generación (+US\$ 60,676.75 con IGV en 3 meses):**
   Entre abril–junio (708.93 MWh) y julio–septiembre (661.34 MWh) el consumo físico se redujo **6.71%**, pero la facturación trimestral en dólares saltó de **US\$ 44,856.49** a **US\$ 105,533.24** debido al alza de la tarifa unitaria desde US\$ 38.59–39.20/MWh hasta **US\$ 103.85/MWh** (julio), **US\$ 110.67/MWh** (agosto) y **US\$ 127.52/MWh** (septiembre), elevando además los recargos sociales (FOSE y FISE) en **+S/ 3,270.52/mes**.
2. **Concentración del Gasto en Hora Punta (18:00 – 23:00):**
   Concentra solo el **22.56%** de la energía física, pero determina el **60.59%** de toda la facturación en Soles sin IGV (**S/ 179,538.62**) y el **38.50%** en Dólares. El pico coincidente crítico de **601.00 kW** del **03/07/2026 a las 18:45** generó frente a junio un sobrecosto directo de **+S/ 2,675.32** (con IGV) en Peaje Principal y **+US\$ 483.60** (con IGV) en Potencia HP.
3. **Multas 100% Evitables por Energía Reactiva (S/ 7,717.62 con IGV / ~S/ 15,435 al año):**
   El cruce con el diagrama unifilar *As Built* (IE-02) demuestra que la sede ya cuenta con **320.8 kVAR** instalados (100 kVAR operativos en `TG-TR1` con FP 0.997 y **220.8 kVAR** en `TG-TR2` subcompensando crónicamente con FP 0.823). Calibrar el banco existente de climatización elimina los **S/ 1,286.27/mes** de penalidad sin compra de equipos nuevos.
4. **Consumo Fantasma Nocturno (23:00 – 07:59) y Balance Energético:**
   Los tres totalizadores principales (`TG-TR2`, `TG-TR1`, `TGE-TR1`) sostienen ~39.5 kW continuos con tienda cerrada (**67,162 kWh** acumulados), destacando el alumbrado del Piso 2 (`TD-A2`) con **15,898.8 kWh** nocturnos. Los tres totalizadores explican el **77.2%** (1,058.34 MWh) del recibo; el **22.8%** restante (311.94 MWh) corresponde a subtableros secundarios sin sensor dedicado (`TD-FE`, ascensores, tomacorrientes, cómputo/UPS y cajas).

---

## 3. Arquitectura Técnica y Estructura del Repositorio

```text
├── .streamlit/config.toml    # Tema corporativo oscuro (Dark Mode SaaS)
├── data_procesada/           # 5 tablas normalizadas (< 2 MB, 0 valores nulos)
│   ├── recibos_kallpa_6m.csv
│   ├── resumen_horario_tableros.csv
│   ├── auditoria_picos_hp.csv
│   ├── mapeo_tableros.csv
│   └── catalogo_equipos.csv
├── app.py                    # Interfaz ejecutiva en Streamlit + Plotly (5 vistas)
├── etl_dinamico.py           # Ingesta dinámica PDF/CSV/Unifilar + Simulador Octubre 2026
├── agente_ia.py              # Consultor IA en streaming (Gemini API + contingencia local)
├── procesar_datos.py         # Script ETL por bloques (755 MB -> tablas normalizadas)
└── requirements.txt          # Dependencias Python
```

### Reglas de integridad implementadas
* **Cero duplicación de consumos:** Separación estricta entre totalizadores (`TG-TR2`, `TG-TR1`, `TGE-TR1`) y sub-medidores internos.
* **Normalización automática de escalas:** Conversión de analizadores en `MW`/`MVAr` a `kW`/`kVAr` y estandarización de subtableros en `VAr`.
* **Grounding anti-alucinación:** El agente consume únicamente un contexto JSON minificado (< 1,500 tokens) del período activo con respuestas estructuradas en 3 bloques (Diagnóstico financiero, Área responsable y Acción con ahorro estimado).

---

## 4. Ejecución Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Configura tu clave de API en `.streamlit/secrets.toml` (o desde la barra lateral de la aplicación):

```toml
GEMINI_API_KEY = "TU_API_KEY_DE_GOOGLE_AI_STUDIO"
```
