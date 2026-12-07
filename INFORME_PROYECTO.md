# Informe del proyecto — Proyecto Integrador "Elite Retail UK"

**Fecha:** 07-12-2026
**Datos:** extracción del TPS en la carpeta `archive/` (7 archivos CSV), cargada al Data Warehouse con `etl_archive.py`.
**Método:** se ejecutó el ETL y se recorrieron las 7 páginas del dashboard con el modo de prueba de Streamlit
(`streamlit.testing.v1.AppTest`), sin errores. Las cifras de este informe salen de esa ejecución y de consultas directas
a `data/elite_retail_dw.db`. Las referencias de código usan `archivo:línea`.

---

## 1. Resumen

El proyecto es una **solución de Business Intelligence** para *Elite Retail UK*. Tiene dos piezas:

1. **`etl_archive.py`** lee los 7 CSV de `archive/`, valida y limpia los datos, asigna claves subrogadas y carga el
   modelo estrella de `DW_Elite_Retail_Destino.sql.txt` en SQLite (`data/elite_retail_dw.db`) y en un CSV por tabla
   (`data/csv/`). Además, guarda el control de calidad en la tabla `etl_calidad`.
2. **`app.py`** es un **dashboard en Streamlit** con un menú lateral: Inicio y Fases 1 a 6. **Todos los textos de
   interpretación se calculan con los datos** (no hay conclusiones escritas a mano).

**Resultado principal con los datos reales:** las ventas de 2025 suman **£8.621,6 millones** con un margen bruto de
**74,8 %**. Las ventas no crecen (tendencia anualizada **+0,8 %**, no significativa) y el margen es casi constante
(74,7 %–74,9 % por mes). Ninguna de las variables de segmentación (lealtad, canal, método de pago, edad, género)
diferencia el gasto. El **programa de fidelización no se traduce en mayor gasto**: el ticket medio de Bronze, Silver,
Gold y Platinum es el mismo (≈ £8.620, ANOVA p = 0,58).

| Tecnología | Uso |
|---|---|
| Python 3 + `sqlite3` | ETL y almacenamiento local del DW |
| pandas / numpy | Transformación y cálculo de KPIs |
| Streamlit | Interfaz web y menú |
| Plotly | Gráficos |
| SciPy (`stats`, `linprog`, `milp`) | Pruebas de hipótesis, programación lineal y entera |
| scikit-learn (`KMeans`, `LinearRegression`, `StandardScaler`) | Segmentación y regresión |
| SQL Server (T-SQL) | Script DDL del DW destino (`DW_Elite_Retail_Destino.sql.txt`) |
| SSIS | Flujo **diseñado** (diagrama en la Fase 2); lo ejecuta `etl_archive.py` |

Versiones instaladas en `.venv`: streamlit 1.65.0, pandas 2.3.3, numpy 2.2.6, plotly 7.2.0, scipy 1.15.3 y
scikit-learn 1.7.2. `requirements.txt` no fija versiones.

---

## 2. Estructura de carpetas

```
SoporteExamFinal/
├── archive/                          Extracción del TPS (CSV), ~80 MB
│   ├── customers_master.csv          100.000 clientes
│   ├── products_catalog.csv          2.000 productos (precio y costo de catálogo)
│   ├── product_categories.csv        10 categorías en 7 departamentos
│   ├── supplier_directory.csv        100 proveedores
│   ├── store_locations.csv           20 tiendas
│   ├── staff_records.csv             500 empleados
│   └── sales_raw_oltp.csv            1.000.000 de transacciones de 2025 (~66 MB)
├── data/                             Salida del ETL (se regenera; no se sube a GitHub)
│   ├── elite_retail_dw.db            DW en SQLite (~138 MB)
│   └── csv/                          Un CSV por tabla del DW
├── etl_archive.py                    ETL archive/ → DW
├── app.py                            Dashboard Streamlit (Inicio + 6 fases)
├── DW_Elite_Retail_Destino.sql.txt   DDL del DW destino en SQL Server
├── INFORME_PROYECTO.md               Este informe
├── README.md                         Instrucciones de ejecución
├── requirements.txt                  Dependencias
└── Proyecto Integrador.docx          Enunciado
```

---

## 3. Cómo se ejecuta

```powershell
.\.venv\Scripts\Activate.ps1
python etl_archive.py        # carga archive/ al DW (~15 s): data/elite_retail_dw.db y data/csv/
streamlit run app.py         # http://localhost:8501
```

Si la base no existe, la app muestra un error y pide ejecutar el ETL (`app.py:1593-1595`). El año de referencia
(`ANIO_REF`) se calcula como el último año con los 12 meses (`anio_referencia()`, `app.py:52`): con estos datos es **2025**.

---

## 4. Flujo de datos

```mermaid
flowchart LR
    subgraph Origen["Origen: extracción del TPS"]
        A[("archive/*.csv<br/>7 archivos")]
    end
    subgraph ETL["etl_archive.py"]
        V["Validación<br/>duplicados, fechas, cantidades,<br/>claves huérfanas, pagos nulos"]
        T["Transformación<br/>precio y costo del catálogo,<br/>tiempo_key = AAAAMM,<br/>claves subrogadas"]
    end
    subgraph DW["Data Warehouse"]
        DB[("data/elite_retail_dw.db<br/>modelo estrella + etl_calidad")]
        CSV["data/csv/*.csv<br/>para SQL Server / SSIS"]
    end
    subgraph App["app.py (Streamlit)"]
        CM["cargar_modelo()<br/>hechos + 7 dimensiones"]
        AN["Fases 1-5<br/>KPIs, estadística, VAN, RFM, PL/PLE"]
        DASH["Fase 6<br/>dashboard con filtros"]
    end
    A --> V --> T --> DB
    T --> CSV
    DB --> CM --> AN --> DASH
```

---

## 5. Datos

### 5.1 Origen y transformación

| Archivo de `archive/` | Destino | Filas | Transformación principal |
|---|---|---|---|
| `customers_master.csv` | `dim_cliente` | 100.000 | `full_name` = nombre + apellido |
| `products_catalog.csv` + `product_categories.csv` | `dim_producto` | 2.000 | Se une la categoría y el departamento |
| `supplier_directory.csv` | `dim_proveedor` | 100 | — |
| `store_locations.csv` | `dim_tienda` | 20 | `manager_id` (101–120) no existe en `staff_records`: queda como "Manager ID n" |
| `staff_records.csv` | `dim_empleado` | 500 | — |
| `sales_raw_oltp.csv` | `dim_metodo_pago` | 4 | Cash, Credit Card, Digital Wallet, Points |
| `sales_raw_oltp.csv` | `fact_ventas` | 1.000.000 | Una línea por `txn_id`; `unit_price` y `unit_cost` del catálogo |
| `event_time` | `dim_tiempo` | 12 | Enero a diciembre de 2025 |

### 5.2 Control de calidad (`etl_calidad`)

| Regla | Filas |
|---|---|
| Transacciones leídas | 1.000.000 |
| Descartadas por `txn_id` duplicado, fecha inválida, cantidad ≤ 0, claves huérfanas o pago nulo | 0 |
| **Aviso:** el empleado figura asignado a otra tienda en `staff_records` (se conserva la tienda de la venta) | **949.755 (95 %)** |
| Filas cargadas en `fact_ventas` | 1.000.000 |

Otras comprobaciones de la Fase 2: 0 teléfonos o géneros nulos, 0 correos inválidos, 0 ventas bajo el costo y
**4.459 clientes con `registration_date` posterior a 2025** (hasta marzo de 2026), lo que es incoherente con las ventas.

### 5.3 Características del dataset que condicionan el análisis

- **Un solo año (2025).** No hay comparaciones interanuales. La app lo detecta y, donde hace falta un periodo base,
  compara el 2.º semestre con el 1.º (`comparacion_periodos()`, `app.py:135`).
- **Precio y costo fijos por producto.** El OLTP no trae precio por transacción, así que cada producto se vende siempre
  al precio de catálogo. El margen solo cambia con el mix: por eso es casi constante.
- **Una línea por ticket** (`line_count = 1`): no se puede analizar la venta cruzada dentro de un ticket.
- **Tiempo mensual:** el DW pierde la fecha y la hora de `event_time`.
- **Distribuciones casi uniformes:** cada nivel de lealtad tiene ≈ 25 % de los clientes y de las ventas; cada tienda,
  ≈ 5 % de las ventas; cada método de pago, ≈ 25 %; cada género, ≈ 33 %. Los correos son `@example.com`, las
  ciudades de los clientes (37.932 distintas) no son británicas y los proveedores están en 86 países. Todo indica que
  la extracción es un **dataset de práctica generado artificialmente**. Las conclusiones son válidas para este dataset,
  pero no deben presentarse como el comportamiento de clientes reales.
- **Nombres de proveedor repetidos:** dos proveedores distintos se llaman "Jones Inc" (ids 45 y 69). La app los separa
  por nombre y país.

---

## 6. Resultados por fase

### Fase 1 · Problema y KPIs

**Problema (calculado en `pagina_fase1()`):** *las ventas no crecen y el programa de fidelización no se traduce en
mayor gasto.*

- Crecimiento de las ventas: **+0,8 %** (tendencia mensual de 2025 anualizada).
- Margen bruto mensual entre **74,7 %** y **74,9 %**.
- Ticket medio igual en los 4 niveles de lealtad (£8.612–£8.631; ANOVA p = 0,58).
- Las tiendas venden casi lo mismo (£426–£437 millones), pero su superficie va de 2.061 a 14.887 pies²: las ventas
  por pie² varían **7,2 veces** (£28.925 a £209.594).
- **Personal Care** es el departamento de menor margen (73,5 %) y **General** el de mayor (76,5 %).

**Objetivo:** elevar el margen bruto de 74,8 % a **76,8 %** (+2 p.p.) mientras crecen las ventas.

| KPI | Valor 2025 | Meta (sobre la línea base de 2025) |
|---|---|---|
| Ventas netas | £8.621.562.381 | Crecer ≥ 8 % anual |
| Margen bruto % | 74,8 % | ≥ 76,8 % |
| Margen bruto | £6.447.386.729 | Crecer ≥ ventas |
| Ticket medio | £8.621,56 | ≥ £9.052,64 (+5 %) |
| Unidades por ticket | 10,51 | ≥ 11,03 (+5 %) |
| Clientes activos | 99.996 | Crecer ≥ 5 % |
| Ventas por pie² | £28.925 – £209.594 | Todas ≥ mediana (£42.713) |
| % ventas online | 25,0 % | Seguimiento |

### Fase 2 · Data Warehouse

Modelo estrella con 7 dimensiones y `fact_ventas` (1.000.000 de filas). Las dimensiones son tipo 1. La página muestra
las fuentes reales de `archive/`, las reglas de calidad evaluadas sobre el DW, la tabla `etl_calidad`, el diagrama del
modelo y un editor SQL de solo lectura.

### Fase 3 · Estadística y modelización

| Análisis | Resultado | Lectura |
|---|---|---|
| Importe por ticket | Media £8.621,56, mediana £7.992,32, asimetría 0,52 | Sesgo moderado a la derecha |
| Estacionalidad | Máximo en enero y mínimo en febrero (11,7 %); CV mensual 3,0 % | Débil: por día, la venta varía solo 1,1 % (febrero tiene menos días) |
| Correlación importe–unidades | ρ = 0,90 | Fuerte: el importe depende de las unidades |
| Correlación importe–edad | ρ = 0,00 | Nula |
| ANOVA / Kruskal-Wallis por nivel de lealtad | p = 0,58 / 0,64 | No hay diferencias |
| t de Welch, margen Online vs. físico | p = 0,67 (72,9 % vs. 72,9 %) | No hay diferencias |
| t de Welch, margen 2.º vs. 1.er semestre | p = 0,14 | Margen estable |
| Chi², método de pago vs. tipo de tienda | p = 0,28, V de Cramér = 0,002 | Independientes; ningún método es exclusivo de un canal |
| Regresión de tendencia (12 meses) | R² = 0,006, pendiente £469.009/mes, p = 0,81 | Sin tendencia; pronóstico 2026 ≈ £8.689 millones |

Con un solo año no se pueden estimar 11 efectos de mes más la tendencia (el modelo quedaría sin grados de libertad),
así que la regresión usa solo la tendencia. Con 24 meses o más, la app vuelve a incluir la estacionalidad.

**Escenarios** (anclados al crecimiento observado, +0,8 %):

| Escenario | Supuestos | Ventas | Margen % |
|---|---|---|---|
| Pesimista | Crecimiento −1,2 %, costos +5 % | £8.516,7 M | 73,5 % |
| Base | Crecimiento +0,8 %, precios y costos de 2025 | £8.689,1 M | 74,8 % |
| Optimista | Crecimiento +1,8 %, precio +4 % (+2 % en Personal Care), costo −4 % en Personal Care | £8.758,8 M | **75,8 %** |

Solo el escenario optimista supera el margen de 2025.

### Fase 4 · Finanzas y marketing

- **Estado de resultados:** ventas £8.621,6 M, costo £2.174,2 M (25,2 %), margen £6.447,4 M. Sin crecimientos (un solo año).
- **Proveedores:** 72 de 100 proveedores concentran el 80 % del costo. El costo está muy repartido, así que no hay
  pocos proveedores clave para renegociar.
- **Contribución por tienda** (con los costos supuestos): todas positivas, entre £317,6 M y £325,8 M. Los costos
  supuestos (personal y local, < £1 M por tienda) son insignificantes frente al margen de cada tienda (~£320 M).
- **Alternativas (VAN a 3 años, tasa 10 %):**

| Alternativa | Impacto anual | VAN |
|---|---|---|
| A. Subir precios de Personal Care (+5 %, elasticidad −1,2) | £2,5 M | £6,2 M |
| B. Renegociar costos de Personal Care (−4 %) | £9,1 M | £22,6 M |
| A+B. Ambas a la vez | £11,1 M | £27,5 M |
| C. Cerrar la tienda de menor contribución (Batesmouth) | −£223,1 M | −£554,8 M |
| D. Programa de lealtad Silver → Gold | −£0,7 M | −£1,9 M |
| E. Campaña en General (+15 % de ventas) | £106,6 M | £265,0 M |

  Con elasticidad −1,8, A y A+B pasan a VAN negativo (−£43,9 M y −£23,3 M): el resultado es muy sensible a ese supuesto.
  D es negativo porque un cliente Gold gasta **−0,2 %** que uno Silver.
- **Clientes:** cada nivel de lealtad tiene ≈ 25 % de los clientes y de las ventas; el gasto por cliente es ≈ £86.000
  en todos.
- **Segmentación RFM (K-Means, k = 4):**

| Segmento | Clientes | Frecuencia media | Gasto medio | % del margen |
|---|---|---|---|---|
| Campeones | 32.066 | 13,2 | £118.436 | 44,2 % |
| Potenciales | 28.409 | 9,8 | £85.279 | 28,1 % |
| Leales | 26.629 | 8,5 | £69.600 | 21,4 % |
| En riesgo | 12.892 | 5,5 | £42.487 | 6,3 % |

- **Oportunidades** (crecimiento del 2.º semestre frente al 1.º): Electronics, Automotive y Toys están sobre la mediana
  de margen y de crecimiento. Furniture es la categoría de menor margen (73,1 %). El canal online es el 25,0 % de las
  ventas y no cambia entre semestres.

### Fase 5 · Optimización

- **Mix óptimo de compras (PL):** con un presupuesto igual al costo de 2025 + 5 %, el margen óptimo es **£6.818,6 M**,
  £48,9 M (+0,7 %) más que el mix actual escalado. La solución lleva casi todas las categorías al tope de demanda (+15 %) y
  reduce Furniture (−40 %, hasta el surtido mínimo) y Beauty (−23,5 %). El presupuesto es la única restricción activa:
  cada £1 adicional genera £2,77 de margen.
- **Cartera de iniciativas (PLE)** con P = £80.000 y K = 3: se eligen **A+B** y **E**. VAN £292,4 M, inversión £65.000,
  impacto £117,6 M/año (≈ +1,36 p.p. de margen sobre las ventas de 2025). No alcanza por sí sola la meta de +2 p.p.

### Fase 6 · Dashboard

KPIs con filtros de año, región, tipo de tienda, departamento y nivel de lealtad. Las conclusiones y recomendaciones se
calculan con la selección. Sin un año anterior, las tarjetas no muestran variaciones y la app lo avisa.

---

## 7. Tabla de cumplimiento

| Requisito | Estado | Evidencia / observación |
|---|---|---|
| Presentación del caso | Cumple | `pagina_inicio()`, cifras calculadas |
| F1 · Problema, objetivo, requerimientos y KPIs | Cumple | Problema y metas calculados sobre 2025 |
| F2 · Fuentes | Cumple | Archivos reales de `archive/` con filas por tabla |
| F2 · Integración y limpieza | Cumple | `etl_archive.py` valida y descarta; `etl_calidad` lo registra |
| F2 · Modelo de datos y construcción del DW | Incompleto | DDL para SQL Server; el SQLite se crea con `to_sql`, sin PK/FK/CHECK |
| F3 · Exploratorio, relaciones, pruebas, regresión | Cumple | Textos de interpretación calculados con p-valores |
| F3 · Modelo y escenarios | Cumple | Escenarios anclados al crecimiento observado |
| F4 · Indicadores financieros | Incompleto | Solo hasta margen bruto; no hay gastos operativos reales |
| F4 · Alternativas e impacto financiero | Cumple, con reservas | Inversiones supuestas muy pequeñas frente al tamaño de la empresa (ver §8) |
| F4 · Clientes, segmentación y oportunidades | Cumple | RFM + K-Means; oportunidades calculadas |
| F4 · Indicadores de marketing | Incompleto | Faltan CLV, retención y churn |
| F5 · PL, PLE y decisión | Cumple | `linprog` y `milp` con precios sombra |
| F6 · Dashboard y recomendaciones | Cumple | Responde a los filtros |

---

## 8. Limitaciones y riesgos

1. **Supuestos desproporcionados para el tamaño de la empresa.** Las inversiones de las alternativas (£10.000–£60.000),
   el costo de personal (£22.000/£11.000 por empleado) y la renta (£25/pie²) se fijaron para una empresa mucho más chica.
   Con ventas de £8.600 M, los VAN y los "ROI" resultan desmedidos (ROI de E > 750.000 %), y la contribución por tienda no
   discrimina. Conviene escalar estos supuestos (p. ej. inversión como % de las ventas del departamento) o justificarlos.
2. **Alternativa E** supone +15 % de ventas en General por una campaña de £35.000: es el supuesto que más pesa en la
   decisión y no tiene respaldo en los datos.
3. **Alternativa D** compara transversalmente Gold y Silver (sesgo de selección); con estos datos, la diferencia es nula.
4. **Un solo año:** no hay interanuales, la regresión no tiene estacionalidad y la RFM mide la recencia en meses dentro de
   2025 (todos los clientes compraron en los últimos 12 meses).
5. **Muestras grandes:** con 1.000.000 de tickets, cualquier diferencia mínima podría salir significativa. Aquí ninguna
   lo es, así que los resultados nulos son sólidos.
6. **Asignación de personal:** cada empleado se asigna a la tienda donde más vendió, porque el 95 % de las ventas lo
   registra alguien asignado a otra tienda en `staff_records`.
7. **SQLite sin restricciones:** `to_sql` (`etl_archive.py:163`) no crea PK, FK, UNIQUE ni CHECK; solo 3 índices.
8. **Reproducibilidad:** `requirements.txt` sin versiones.

---

## 9. Mejoras por prioridad

### Alta
1. Escalar los supuestos de inversión y de costos operativos al tamaño de la empresa (§8.1) y revisar la alternativa E.
2. Pedir al área de datos más historia (2023–2024) para recuperar las comparaciones interanuales y la estacionalidad.
3. Pedir el precio real de cada transacción (descuentos, promociones) para que el margen refleje decisiones comerciales.

### Media
4. Corregir en el origen las 4.459 fechas de registro posteriores a 2025 y la asignación de empleados a tiendas.
5. Crear el SQLite con el DDL equivalente (PK/FK/CHECK) o cargar el SQL Server con el script.
6. Agregar CLV, retención y churn (Fase 4) y fijar versiones en `requirements.txt`.

### Baja
7. Conservar la fecha y la hora de `event_time` en el DW (análisis por día de la semana y franja horaria).
8. Permitir elegir `k` en K-Means.
