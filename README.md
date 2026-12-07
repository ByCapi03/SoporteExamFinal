# Proyecto Integrador — Elite Retail UK (Dashboard BI en Python)

Dashboard en **Streamlit** que desarrolla las 6 fases del Proyecto Integrador sobre el Data Warehouse
`DW_Elite_Retail_Destino` (ver `DW_Elite_Retail_Destino.sql.txt`).

## Cómo ejecutarlo (Windows / PowerShell)

```powershell
cd "C:\Users\MSI CYBORG 15 A13V\Downloads\SoporteExamFinal"
.\.venv\Scripts\Activate.ps1          # entorno virtual ya creado
python etl_archive.py                 # carga los datos reales de archive/ al DW (≈15 s)
streamlit run app.py                  # abre http://localhost:8501
```

Si es un equipo nuevo (por ejemplo, al clonar el repositorio): `python -m venv .venv`, actívalo, ejecuta
`pip install -r requirements.txt` y después `python etl_archive.py`. La carpeta `data/` no se sube a GitHub
(la base pesa ~138 MB, más que el límite de 100 MB por archivo): el ETL la genera desde `archive/`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `archive/` | Extracción **real** del TPS (CSV): clientes, productos, categorías, proveedores, tiendas, empleados y 1.000.000 de transacciones de 2025. |
| `etl_archive.py` | ETL: limpia `archive/`, asigna claves subrogadas y carga el esquema estrella en `data/elite_retail_dw.db` (SQLite) y `data/csv/*.csv`. Guarda el control de calidad en la tabla `etl_calidad`. |
| `app.py` | Dashboard con un menú lateral: Inicio y Fases 1 a 6. Todos los textos de interpretación se calculan con los datos. |
| `INFORME_PROYECTO.md` | Informe del proyecto con los resultados de los datos reales, cumplimiento, limitaciones y mejoras. |
| `requirements.txt` | Librerías: streamlit, pandas, numpy, plotly, scipy y scikit-learn. |

## Contenido del menú

| Menú | Materia | Qué incluye |
|---|---|---|
| Inicio | — | Presentación del caso y KPIs generales |
| Fase 1 | Proyecto Integrador I | Problema, objetivos, requerimientos de información y tabla de KPIs |
| Fase 2 | Data Warehousing | Fuentes del TPS, flujo ETL en SSIS, reglas de calidad evaluadas, modelo estrella, explorador de tablas y consultas SQL ejecutables |
| Fase 3 | Estadística IV / Modelización I | Estadística descriptiva, correlaciones, ANOVA, Kruskal-Wallis, t de Welch, Chi², regresión de tendencia y pronóstico (con estacionalidad cuando hay ≥ 24 meses), simulador de escenarios |
| Fase 4 | Dir. Financiera / Dir. Marketing | Estado de resultados, Pareto de proveedores, contribución por tienda, VAN/ROI/payback de 5 alternativas, segmentación RFM con K-Means y matriz de oportunidades |
| Fase 5 | Optimización I | Programación lineal (mix óptimo de compras con precios sombra) y programación entera (cartera de iniciativas) |
| Fase 6 | Todas | Dashboard con filtros, KPIs frente al año anterior (si existe), conclusiones y recomendaciones, descarga en CSV |

## Importante

- Los datos provienen del TPS (`archive/`). Cubren **un solo año (2025)**, así que las comparaciones
  interanuales no están disponibles.
- El OLTP no trae precio por transacción: el ETL toma `retail_price` y `unit_cost` del catálogo de productos.
- `manager_id` de las tiendas (101–120) no existe en `staff_records`; en `dim_tienda` queda como "Manager ID n".
- El 95 % de las ventas las registra un empleado que figura asignado a otra tienda en `staff_records`.
  Se conserva la tienda de la transacción.
- Los costos operativos por tienda (renta, personal, plataforma online) **no existen en el DW**. Son supuestos
  que se pueden editar en la Fase 4.
