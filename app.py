"""
Proyecto Integrador - Elite Retail UK
Solución de Business Intelligence para la toma de decisiones.

Dashboard en Streamlit con un menú que recorre las 6 fases del proyecto.
Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

DB_PATH = Path(__file__).parent / "data" / "elite_retail_dw.db"
ANIO_REF: int | None = None  # se calcula en main() con anio_referencia(): último año con los 12 meses
COLORES = px.colors.qualitative.Safe
MEJORA_MARGEN_PP = 2  # Meta: margen bruto % del año de referencia + 2 p.p. (ver meta_margen_pct())

st.set_page_config(page_title="Elite Retail UK · Proyecto Integrador", page_icon="📊", layout="wide")


# =========================================================================== #
# Utilidades
# =========================================================================== #
def gbp(x: float, dec: int = 0) -> str:
    return f"£{x:,.{dec}f}"


def pct(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}%"


@st.cache_data
def cargar_tablas() -> dict[str, pd.DataFrame]:
    nombres = ["dim_tiempo", "dim_cliente", "dim_producto", "dim_proveedor", "dim_tienda",
               "dim_empleado", "dim_metodo_pago", "fact_ventas"]
    with sqlite3.connect(DB_PATH) as con:
        return {n: pd.read_sql(f"SELECT * FROM {n}", con) for n in nombres}


@st.cache_data
def anio_referencia() -> int | None:
    """Último año con los 12 meses presentes en fact_ventas (año completo). None si no hay ninguno."""
    t = cargar_tablas()
    meses = (t["fact_ventas"][["tiempo_key"]].drop_duplicates()
             .merge(t["dim_tiempo"], on="tiempo_key").groupby("año")["mes"].nunique())
    completos = meses[meses == 12]
    return int(completos.index.max()) if len(completos) else None


def aviso_comparacion(d: pd.DataFrame, anio: int, base: int) -> str | None:
    """Devuelve un aviso si el año `base` no es comparable con `anio` (sin datos o con meses distintos)."""
    m_act = set(d.loc[d["año"] == anio, "mes"].unique())
    m_base = set(d.loc[d["año"] == base, "mes"].unique())
    if not m_base:
        return f"No hay datos de {base} para comparar con {anio}."
    if m_base != m_act:
        return (f"{base} tiene {len(m_base)} meses con datos y {anio} tiene {len(m_act)}: "
                "la comparación no es homogénea.")
    return None


@st.cache_data
def cargar_modelo() -> pd.DataFrame:
    """Une la tabla de hechos con sus dimensiones (vista analítica desnormalizada)."""
    t = cargar_tablas()
    cli = t["dim_cliente"][["cliente_key", "customer_id", "full_name", "gender", "city", "loyalty_tier_name",
                            "date_of_birth", "registration_date"]].rename(columns={"city": "ciudad_cliente"})
    prod = t["dim_producto"][["producto_key", "product_name", "brand", "category_name", "department", "weight_kg"]]
    prov = t["dim_proveedor"][["proveedor_key", "company_name", "country", "payment_terms", "credit_limit"]] \
        .rename(columns={"country": "pais_proveedor"})
    tienda = t["dim_tienda"][["tienda_key", "store_name", "store_type", "region", "square_footage"]]
    emp = t["dim_empleado"][["empleado_key", "staff_id", "job_title", "is_full_time"]]
    pago = t["dim_metodo_pago"][["metodo_pago_key", "payment_method_name"]]
    df = (t["fact_ventas"]
          .merge(t["dim_tiempo"], on="tiempo_key")
          .merge(cli, on="cliente_key").merge(prod, on="producto_key").merge(prov, on="proveedor_key")
          .merge(tienda, on="tienda_key").merge(emp, on="empleado_key").merge(pago, on="metodo_pago_key"))
    df["fecha"] = pd.to_datetime(df["año"].astype(str) + "-" + df["mes"].astype(str) + "-01")
    nac = pd.to_datetime(df["date_of_birth"])
    df["edad"] = ((pd.Timestamp(f"{ANIO_REF}-12-31") - nac).dt.days // 365).astype(int)
    df["grupo_edad"] = pd.cut(df["edad"], [17, 25, 35, 45, 55, 65, 120],
                              labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"])
    df["canal"] = np.where(es_online(df["store_type"]), "Online", "Tienda física")
    return df


def es_online(store_type: pd.Series) -> pd.Series:
    """Tiendas del canal online (en el TPS real el tipo es 'Online Warehouse')."""
    return store_type.astype(str).str.contains("Online", case=False)


@st.cache_data
def departamentos_clave() -> tuple[str, str]:
    """(departamento de menor margen %, departamento de mayor margen %) en el año de referencia."""
    d = cargar_modelo()
    d = d[d["año"] == ANIO_REF].groupby("department")[["gross_margin", "sales_amount"]].sum()
    mp = (d.gross_margin / d.sales_amount).sort_values()
    return str(mp.index[0]), str(mp.index[-1])


@st.cache_data
def meta_margen_pct() -> float:
    """Meta de margen bruto %: el margen del año de referencia + MEJORA_MARGEN_PP (Fase 1 y Fase 6)."""
    d = cargar_modelo()
    d = d[d["año"] == ANIO_REF]
    return round(100 * d.gross_margin.sum() / d.sales_amount.sum() + MEJORA_MARGEN_PP, 1)


@st.cache_data
def crecimiento_observado() -> tuple[float, str]:
    """Crecimiento anual de las ventas (%) observado en los datos y cómo se midió.
    Con el año anterior comparable: variación interanual. Si no: tendencia lineal mensual del año de
    referencia, anualizada (pendiente × 12 / venta media mensual)."""
    df = cargar_modelo()
    if aviso_comparacion(df, ANIO_REF, ANIO_REF - 1) is None:
        v1 = df.loc[df["año"] == ANIO_REF, "sales_amount"].sum()
        v0 = df.loc[df["año"] == ANIO_REF - 1, "sales_amount"].sum()
        return var_pct(v1, v0), f"variación {ANIO_REF} vs {ANIO_REF - 1}"
    m = df[df["año"] == ANIO_REF].groupby("mes").sales_amount.sum().sort_index()
    pendiente = np.polyfit(np.arange(len(m)), m.values, 1)[0]
    return 100 * pendiente * 12 / m.mean(), f"tendencia mensual de {ANIO_REF} anualizada"


def comparacion_periodos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(periodo actual, periodo base, etiqueta). Usa el año anterior si es comparable; si no, compara el
    segundo semestre del año de referencia con el primero."""
    if aviso_comparacion(df, ANIO_REF, ANIO_REF - 1) is None:
        return df[df["año"] == ANIO_REF], df[df["año"] == ANIO_REF - 1], f"{ANIO_REF} vs {ANIO_REF - 1}"
    d = df[df["año"] == ANIO_REF]
    return d[d.semestre == 2], d[d.semestre == 1], f"2.º vs 1.er semestre de {ANIO_REF}"


def kpis(d: pd.DataFrame) -> dict:
    ventas = d.sales_amount.sum()
    margen = d.gross_margin.sum()
    tickets = d.sale_id.nunique()
    return {
        "ventas": ventas, "costo": d.cost_amount.sum(), "margen": margen,
        "margen_pct": 100 * margen / ventas if ventas else 0,
        "tickets": tickets, "ticket_medio": ventas / tickets if tickets else 0,
        "unidades": d.quantity.sum(), "clientes": d.customer_id.nunique(),
        "upt": d.quantity.sum() / tickets if tickets else 0,
    }


def var_pct(actual: float, anterior: float) -> float | None:
    return None if not anterior else 100 * (actual - anterior) / anterior


def tarjetas_kpi(d: pd.DataFrame, d_ant: pd.DataFrame | None = None):
    k = kpis(d)
    ka = kpis(d_ant) if d_ant is not None and len(d_ant) else None

    def delta(clave, es_pp=False):
        if not ka:
            return None
        if es_pp:
            return f"{k[clave] - ka[clave]:+.1f} p.p."
        v = var_pct(k[clave], ka[clave])
        return None if v is None else f"{v:+.1f}%"

    c = st.columns(6)
    c[0].metric("Ventas", gbp(k["ventas"]), delta("ventas"))
    c[1].metric("Margen bruto", gbp(k["margen"]), delta("margen"))
    c[2].metric("Margen %", pct(k["margen_pct"]), delta("margen_pct", True))
    c[3].metric("Tickets", f"{k['tickets']:,}", delta("tickets"))
    c[4].metric("Ticket medio", gbp(k["ticket_medio"], 2), delta("ticket_medio"))
    c[5].metric("Clientes activos", f"{k['clientes']:,}", delta("clientes"))


def resumen_por(d: pd.DataFrame, col: str | list) -> pd.DataFrame:
    g = d.groupby(col, observed=True).agg(ventas=("sales_amount", "sum"), costo=("cost_amount", "sum"),
                                          margen=("gross_margin", "sum"), unidades=("quantity", "sum"),
                                          tickets=("sale_id", "nunique")).reset_index()
    g["margen_pct"] = 100 * g.margen / g.ventas
    g["part_ventas_pct"] = 100 * g.ventas / g.ventas.sum()
    return g


def fmt_tabla(df: pd.DataFrame):
    formatos = {}
    for c in df.columns:
        if c in ("ventas", "costo", "margen", "ventas_ft2", "ticket_medio") or c.startswith("£"):
            formatos[c] = "£{:,.0f}"
        elif c.endswith("_pct") or c.endswith("%"):
            formatos[c] = "{:.1f}%"
        elif c in ("unidades", "tickets"):
            formatos[c] = "{:,.0f}"
    return df.style.format(formatos)


# =========================================================================== #
# Modelos compartidos (Fase 4 y Fase 5)
# =========================================================================== #
@st.cache_data
def rentabilidad_tiendas(renta_ft2: float, costo_ft: float, costo_pt: float, costo_online: float,
                         anio: int | None = None) -> pd.DataFrame:
    df = cargar_modelo()
    d = df[df["año"] == (anio or ANIO_REF)]
    r = resumen_por(d, ["store_name", "store_type", "region", "square_footage"])
    # Empleado -> tienda principal (la tienda donde registra más ventas)
    emp_tienda = (d.groupby(["staff_id", "store_name", "is_full_time"]).size().reset_index(name="n")
                  .sort_values("n").drop_duplicates("staff_id", keep="last"))
    emp_tienda["costo_personal"] = np.where(emp_tienda.is_full_time == 1, costo_ft, costo_pt)
    personal = emp_tienda.groupby("store_name").agg(empleados=("staff_id", "count"),
                                                    costo_personal=("costo_personal", "sum"))
    r = r.merge(personal, on="store_name", how="left").fillna({"empleados": 0, "costo_personal": 0})
    r["costo_local"] = np.where(es_online(r.store_type), costo_online, r.square_footage * renta_ft2)
    r["contribucion"] = r.margen - r.costo_personal - r.costo_local
    r["contribucion_pct"] = 100 * r.contribucion / r.ventas
    r["ventas_ft2"] = np.where(r.square_footage > 0, r.ventas / r.square_footage.replace(0, np.nan), np.nan)
    return r.sort_values("contribucion", ascending=False)


def evaluar_alternativas(p: dict) -> pd.DataFrame:
    """Calcula el impacto anual en margen y el VAN de cada alternativa de decisión (base: último año)."""
    df = cargar_modelo()
    d = df[df["año"] == ANIO_REF]
    dep_bajo, dep_alto = departamentos_clave()
    bajo = d[d.department == dep_bajo]
    V, C = bajo.sales_amount.sum(), bajo.cost_amount.sum()
    filas = []

    # Cada fila: (código, alternativa, inversión, impacto anual, supuesto, nº de iniciativas para el límite K)
    # A) Subida de precio en el departamento de menor margen, con elasticidad
    dp, e = p["subida_precio"] / 100, p["elasticidad"]
    dq = e * dp
    nuevo = (1 + dq) * (V * (1 + dp) - C)
    filas.append(("A", f"A. Subir precios {dep_bajo}", p["inv_A"], nuevo - (V - C),
                  f"+{p['subida_precio']}% precio, elasticidad {e} → volumen {dq * 100:+.1f}%", 1))

    # B) Renegociación de costos con los proveedores del departamento de menor margen (volumen actual)
    bc = p["baja_costo"] / 100
    filas.append(("B", f"B. Renegociar costos con proveedores de {dep_bajo}", p["inv_B"], C * bc,
                  f"-{p['baja_costo']}% en costo unitario", 1))

    # A+B) Efecto conjunto: el ahorro de costo se aplica sobre el volumen ya reducido por la subida de precio,
    # por eso es menor que la suma de A y B. Inversión = inv_A + inv_B (cada una una sola vez); cuenta como 2.
    nuevo_ab = (1 + dq) * (V * (1 + dp) - C * (1 - bc))
    filas.append(("A+B", f"A+B. Subir precios y renegociar costos de {dep_bajo}", p["inv_A"] + p["inv_B"],
                  nuevo_ab - (V - C),
                  f"+{p['subida_precio']}% precio y -{p['baja_costo']}% costo, volumen {dq * 100:+.1f}%", 2))

    # C) Cierre de la tienda de menor contribución
    rt = rentabilidad_tiendas(p["renta_ft2"], p["costo_ft"], p["costo_pt"], p["costo_online"])
    fisicas = rt[~es_online(rt.store_type)]
    peor = fisicas.iloc[-1]
    impacto_c = -peor.margen * (1 - p["transferencia"] / 100) + peor.costo_personal + peor.costo_local
    filas.append(("C", f"C. Cerrar {peor.store_name}", p["inv_C"], impacto_c,
                  f"se transfiere {p['transferencia']}% de su margen a otras tiendas/online", 1))

    # D) Programa de lealtad: migrar clientes Silver a Gold
    por_cli = d.groupby(["customer_id", "loyalty_tier_name"]).agg(v=("sales_amount", "sum"),
                                                                  m=("gross_margin", "sum")).reset_index()
    gasto = por_cli.groupby("loyalty_tier_name").v.mean()
    mg = d.gross_margin.sum() / d.sales_amount.sum()
    n_silver = (por_cli.loyalty_tier_name == "Silver").sum()
    migrados = n_silver * p["migracion"] / 100
    impacto_d = migrados * (gasto["Gold"] - gasto["Silver"]) * mg - migrados * p["incentivo"]
    filas.append(("D", "D. Programa de lealtad (Silver → Gold)", p["inv_D"], impacto_d,
                  f"{migrados:,.0f} clientes migrados, incentivo £{p['incentivo']}/cliente/año", 1))

    # E) Campaña de marketing para el departamento de mayor margen
    alto = d[d.department == dep_alto]
    filas.append(("E", f"E. Campaña de {dep_alto} (departamento de mayor margen)", p["inv_E"],
                  alto.gross_margin.sum() * p["uplift_belleza"] / 100,
                  f"+{p['uplift_belleza']}% de ventas en {dep_alto}", 1))

    res = pd.DataFrame(filas, columns=["codigo", "alternativa", "inversion", "impacto_anual", "supuesto",
                                       "n_iniciativas"])
    r, n = p["tasa"] / 100, p["horizonte"]
    factor = sum(1 / (1 + r) ** t for t in range(1, n + 1))
    res["VAN"] = -res.inversion + res.impacto_anual * factor
    res["payback_anios"] = np.where(res.impacto_anual > 0, res.inversion / res.impacto_anual, np.nan)
    res["ROI_pct"] = np.where(res.inversion > 0, 100 * res.VAN / res.inversion, np.nan)
    return res


PARAMS_DEFECTO = dict(subida_precio=5, elasticidad=-1.2, baja_costo=4, transferencia=30, migracion=20,
                      incentivo=25, uplift_belleza=15, inv_A=10000, inv_B=20000, inv_C=60000, inv_D=40000,
                      inv_E=35000, tasa=10, horizonte=3, renta_ft2=25, costo_ft=22000, costo_pt=11000,
                      costo_online=150000)


def params() -> dict:
    return st.session_state.setdefault("params", PARAMS_DEFECTO.copy())


@st.cache_data
def segmentacion_rfm(k: int = 4) -> tuple[pd.DataFrame, list]:
    df = cargar_modelo()
    rfm = df.groupby("customer_id").agg(ultima=("tiempo_key", "max"), frecuencia=("sale_id", "nunique"),
                                        monetario=("sales_amount", "sum"), margen=("gross_margin", "sum"),
                                        tier=("loyalty_tier_name", "first"), edad=("edad", "first"),
                                        ciudad=("ciudad_cliente", "first")).reset_index()
    rfm["recencia_meses"] = (ANIO_REF - rfm.ultima // 100) * 12 + (12 - rfm.ultima % 100)
    X = StandardScaler().fit_transform(np.column_stack([np.log1p(rfm.recencia_meses),
                                                        np.log1p(rfm.frecuencia), np.log1p(rfm.monetario)]))
    inercias = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(X).inertia_ for i in range(2, 9)]
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rfm["cluster"] = km.labels_
    # nombrar los clusters ordenándolos por "valor" (alta frecuencia y monto, baja recencia)
    c = km.cluster_centers_
    valor = -c[:, 0] + c[:, 1] + c[:, 2]
    orden = np.argsort(-valor)
    nombres_base = ["Campeones", "Leales", "Potenciales", "En riesgo", "Hibernando", "Perdidos", "Nuevos", "Otros"]
    mapa = {int(cl): nombres_base[i] for i, cl in enumerate(orden)}
    rfm["segmento"] = rfm.cluster.map(mapa)
    return rfm, inercias


# =========================================================================== #
# Páginas
# =========================================================================== #
def pagina_inicio():
    df = cargar_modelo()
    st.title("📊 Elite Retail UK — Solución de Business Intelligence")
    st.caption("Proyecto Integrador · Solución de inteligencia de negocios para la toma de decisiones")
    st.info("**Fuente de datos:** extracción del TPS (carpeta `archive/`) cargada al Data Warehouse "
            "`DW_Elite_Retail_Destino` con `etl_archive.py`.", icon="ℹ️")

    tipos = ", ".join(f"*{t}*" for t in sorted(df.store_type.unique()))
    deps = ", ".join(sorted(df.department.unique()))
    niveles = [n for n in ["Bronze", "Silver", "Gold", "Platinum"] if n in set(df.loyalty_tier_name)]
    niveles += sorted(set(df.loyalty_tier_name) - set(niveles))
    meses = df[["año", "mes"]].drop_duplicates()
    st.header("Presentación del caso")
    st.markdown(f"""
**Elite Retail UK** es una cadena minorista británica con **{df.store_name.nunique()} puntos de venta**
de tipo {tipos}. Vende {df.product_name.nunique():,} productos de los departamentos **{deps}**, comprados a
{df.company_name.nunique()} proveedores, y cuenta con un programa de fidelización de {len(niveles)} niveles
(*{", ".join(niveles)}*).

La empresa registra sus operaciones en un sistema transaccional (TPS). La extracción disponible (carpeta `archive/`)
contiene **{df.sale_id.nunique():,} transacciones** de **{df.customer_id.nunique():,} clientes** en
**{len(meses)} meses** ({int(df["año"].min())}–{int(df["año"].max())}). Para analizarlas se construyó un
**Data Warehouse** (`DW_Elite_Retail_Destino`) con un modelo estrella, cargado con el ETL `etl_archive.py`.
""")
    # Variación interanual (año de referencia vs. año anterior); el acumulado se muestra aparte.
    act = kpis(df[df["año"] == ANIO_REF])
    ant_ok = aviso_comparacion(df, ANIO_REF, ANIO_REF - 1) is None
    ant = kpis(df[df["año"] == ANIO_REF - 1]) if ant_ok else None
    c = st.columns(3)
    c[0].metric(f"Ventas {ANIO_REF}", gbp(act["ventas"]),
                f"{var_pct(act['ventas'], ant['ventas']):+.1f}% vs {ANIO_REF - 1}" if ant else None)
    c[1].metric(f"Margen bruto % {ANIO_REF}", pct(act["margen_pct"]),
                f"{act['margen_pct'] - ant['margen_pct']:+.1f} p.p. vs {ANIO_REF - 1}" if ant else None)
    c[2].metric(f"Clientes activos {ANIO_REF}", f"{act['clientes']:,}",
                f"{var_pct(act['clientes'], ant['clientes']):+.1f}% vs {ANIO_REF - 1}" if ant else None)
    if not ant_ok:
        st.warning(aviso_comparacion(df, ANIO_REF, ANIO_REF - 1))
    anio_ini = int(df["año"].min())
    if anio_ini < ANIO_REF - 1 and aviso_comparacion(df, ANIO_REF, anio_ini) is None:
        ini = kpis(df[df["año"] == anio_ini])
        st.caption(f"**Acumulado {anio_ini}–{ANIO_REF}:** ventas {var_pct(act['ventas'], ini['ventas']):+.1f}%, "
                   f"margen bruto % {act['margen_pct'] - ini['margen_pct']:+.1f} p.p., "
                   f"clientes activos {var_pct(act['clientes'], ini['clientes']):+.1f}%.")

    st.header("Cómo navegar")
    st.markdown("""
Usa el **menú lateral** para recorrer las fases del proyecto:

| Fase | Materia | Contenido |
|---|---|---|
| 1 | Proyecto Integrador I | Problema, objetivos, requerimientos de información y KPIs |
| 2 | Data Warehousing | Fuentes, ETL, limpieza, modelo estrella, explorador SQL |
| 3 | Métodos Estadísticos IV · Modelización Empresarial I | Análisis exploratorio, pruebas estadísticas, regresión y pronóstico, simulador de escenarios |
| 4 | Dirección Financiera · Dirección de Marketing | Márgenes, rentabilidad por tienda, evaluación de alternativas (VAN), segmentación RFM |
| 5 | Optimización Empresarial I | Programación lineal (mix de compras) y entera (cartera de iniciativas) |
| 6 | Todas las materias | Dashboard de KPIs con filtros y recomendaciones finales |
""")


def pagina_fase1():
    df = cargar_modelo()
    st.title("Fase 1 · Identificación del problema empresarial")
    st.caption("Materia: Proyecto Integrador I")

    anual = resumen_por(df, "año")
    ref = df[df["año"] == ANIO_REF]
    st.header("1.1 Problema u oportunidad")
    # Interanual (año de referencia vs. anterior) y, aparte, el acumulado desde el primer año comparable.
    a1 = anual[anual["año"] == ANIO_REF].iloc[0]
    aviso_ant = aviso_comparacion(df, ANIO_REF, ANIO_REF - 1)
    dm = None
    if aviso_ant:
        interanual = f"No se calcula la variación interanual: {aviso_ant}"
    else:
        a_ant = anual[anual["año"] == ANIO_REF - 1].iloc[0]
        dm = a1.margen_pct - a_ant.margen_pct
        interanual = (f"En {ANIO_REF} frente a {ANIO_REF - 1}, las ventas variaron **{var_pct(a1.ventas, a_ant.ventas):+.1f}%** "
                      f"y el margen bruto pasó de **{a_ant.margen_pct:.1f}%** a **{a1.margen_pct:.1f}%** "
                      f"(**{dm:+.1f} p.p.**).")
    a0 = anual.iloc[0]
    acumulado = ""
    if int(a0["año"]) < ANIO_REF - 1 and aviso_comparacion(df, ANIO_REF, int(a0["año"])) is None:
        acumulado = (f"\n\n*Acumulado {int(a0['año'])}–{ANIO_REF}:* ventas **{var_pct(a1.ventas, a0.ventas):+.1f}%**, "
                     f"margen bruto de {a0.margen_pct:.1f}% a {a1.margen_pct:.1f}% "
                     f"(**{a1.margen_pct - a0.margen_pct:+.1f} p.p.**).")

    # Hallazgos calculados con el año de referencia
    g_obs, g_desc = crecimiento_observado()
    mens = resumen_por(ref, "mes")
    precios_var = int(ref.groupby("producto_key").unit_price.nunique().gt(1).sum())
    tk = ref.groupby("sale_id").agg(importe=("sales_amount", "sum"), tier=("loyalty_tier_name", "first"))
    medias_t = tk.groupby("tier").importe.mean()
    p_leal = stats.f_oneway(*[g.importe.values for _, g in tk.groupby("tier")]).pvalue if len(medias_t) > 1 else 1.0
    tiendas = resumen_por(ref, ["store_name", "square_footage"])
    tiendas = tiendas[tiendas.square_footage > 0].assign(v_ft2=lambda x: x.ventas / x.square_footage)
    dep_bajo, dep_alto = departamentos_clave()
    dep_m = resumen_por(ref, "department").set_index("department").margen_pct

    ventas_txt = ("las ventas no crecen" if abs(g_obs) < 2 else "las ventas caen" if g_obs < 0 else "las ventas crecen")
    titulo = ventas_txt
    if dm is not None and dm < 0:
        titulo += " y el margen cae"
    if p_leal >= 0.05:
        titulo += (" y" if " y " not in titulo else ";") + " el programa de fidelización no se traduce en mayor gasto"
    hallazgos = [
        f"Crecimiento de las ventas: **{g_obs:+.1f}%** ({g_desc}).",
        f"Margen bruto mensual entre **{mens.margen_pct.min():.1f}%** y **{mens.margen_pct.max():.1f}%**. " +
        ("Cada producto se vende siempre al mismo precio y costo de catálogo: el margen solo cambia si cambia el mix."
         if precios_var == 0 else f"{precios_var} productos cambiaron de precio en el año."),
        (f"El ticket medio es prácticamente igual en todos los niveles de lealtad (£{medias_t.min():,.0f}–"
         f"£{medias_t.max():,.0f}; ANOVA p = {p_leal:.2f})." if p_leal >= 0.05 else
         f"El ticket medio difiere entre niveles de lealtad (£{medias_t.min():,.0f} {medias_t.idxmin()} – "
         f"£{medias_t.max():,.0f} {medias_t.idxmax()}; ANOVA p = {p_leal:.1e})."),
        f"Las tiendas venden entre {gbp(tiendas.ventas.min())} y {gbp(tiendas.ventas.max())} al año, pero su superficie "
        f"va de {tiendas.square_footage.min():,.0f} a {tiendas.square_footage.max():,.0f} pies²: las ventas por pie² "
        f"varían **{tiendas.v_ft2.max() / tiendas.v_ft2.min():.1f} veces** entre la mejor y la peor.",
        f"**{dep_bajo}** es el departamento de menor margen ({dep_m[dep_bajo]:.1f}%) y **{dep_alto}** el de mayor "
        f"({dep_m[dep_alto]:.1f}%).",
    ]
    st.error(f"**Problema: {titulo}.**\n\n{interanual}{acumulado}\n\n" + "\n".join(f"- {h}" for h in hallazgos))
    c1, c2 = st.columns(2)
    mensual = resumen_por(df, "fecha").sort_values("fecha")
    fig = go.Figure()
    fig.add_bar(x=mensual.fecha, y=mensual.ventas, name="Ventas (£)", marker_color=COLORES[0])
    fig.add_scatter(x=mensual.fecha, y=mensual.margen_pct, name="Margen %", yaxis="y2", mode="lines+markers",
                    line=dict(color=COLORES[1], width=3))
    fig.update_layout(title="Ventas mensuales vs. margen bruto %", legend=dict(orientation="h"), height=380,
                      yaxis2=dict(overlaying="y", side="right",
                                  range=[mensual.margen_pct.min() - 1, mensual.margen_pct.max() + 1]))
    c1.plotly_chart(fig, width="stretch")
    dep = resumen_por(ref, "department").sort_values("ventas")
    fig = px.scatter(dep, x="part_ventas_pct", y="margen_pct", size="ventas", text="department",
                     title=f"Departamentos {ANIO_REF}: participación en ventas vs. margen",
                     labels={"part_ventas_pct": "% de las ventas", "margen_pct": "Margen %"}, height=380)
    fig.update_traces(textposition="top center")
    c2.plotly_chart(fig, width="stretch")

    st.markdown("""
**Oportunidad:** usar los datos integrados en el Data Warehouse para **reorientar el mix de productos, renegociar
con proveedores, rediseñar el programa de fidelización y decidir sobre la red de tiendas**, de modo que la empresa
vuelva a crecer y eleve su margen.
""")

    st.header("1.2 Objetivo del proyecto")
    st.markdown(f"""
**Objetivo general:** diseñar e implementar una solución de Business Intelligence para Elite Retail UK que
integre datos de ventas, clientes, productos, proveedores y tiendas, y que apoye decisiones orientadas a
**elevar el margen bruto de {a1.margen_pct:.1f}% a {meta_margen_pct():.1f}%** (+{MEJORA_MARGEN_PP} p.p.) mientras
crecen las ventas.

**Objetivos específicos**
1. Construir un Data Warehouse en modelo estrella que integre y limpie la información del TPS.
2. Identificar con métodos estadísticos los patrones y factores que explican las ventas y el margen.
3. Modelar y simular escenarios de precio, costo y volumen.
4. Evaluar financieramente alternativas de decisión (VAN, ROI, payback).
5. Segmentar a los clientes y detectar oportunidades comerciales.
6. Optimizar el mix de compras y la cartera de iniciativas con restricciones reales.
7. Presentar los KPIs en un dashboard interactivo con recomendaciones.
""")

    st.header("1.3 Requerimientos de información")
    req = pd.DataFrame([
        ("¿Cuánto vendemos y ganamos por mes, semestre y año?", "Dirección General", "dim_tiempo + fact_ventas", "Mensual"),
        ("¿Qué departamentos, categorías y marcas generan más margen?", "Comercial / Category Managers", "dim_producto", "Mensual"),
        ("¿Qué tiendas y regiones son más rentables por pie²?", "Operaciones", "dim_tienda", "Mensual"),
        ("¿Qué proveedores concentran el costo y con qué condiciones de pago?", "Compras / Finanzas", "dim_proveedor", "Trimestral"),
        ("¿Quiénes son nuestros mejores clientes y cuáles están en riesgo?", "Marketing / CRM", "dim_cliente", "Mensual"),
        ("¿Cómo pagan los clientes y cuánto pesa el canal online?", "Finanzas / E-commerce", "dim_metodo_pago, dim_tienda", "Mensual"),
        ("¿Qué productividad tiene el personal?", "RR. HH. / Operaciones", "dim_empleado", "Trimestral"),
    ], columns=["Pregunta de negocio", "Usuario", "Dimensión del DW", "Frecuencia"])
    st.dataframe(req, width="stretch", hide_index=True)

    st.header("1.4 Indicadores clave (KPIs)")
    ref = df[df["año"] == ANIO_REF]
    k_act = kpis(ref)
    hay_ant = aviso_comparacion(df, ANIO_REF, ANIO_REF - 1) is None
    k_ant = kpis(df[df["año"] == ANIO_REF - 1]) if hay_ant else None

    def ant(fmt):  # valor del año anterior, o "—" si no hay datos comparables
        return fmt(k_ant) if k_ant else "—"

    tiendas = resumen_por(ref, ["store_name", "square_footage"])
    v_ft2 = (tiendas.ventas / tiendas.square_footage.where(tiendas.square_footage > 0))
    online_pct = 100 * ref.loc[ref.canal == "Online", "sales_amount"].sum() / ref.sales_amount.sum()
    tabla = pd.DataFrame([
        ("Ventas netas", "Σ quantity × unit_price", "Crecer ≥ 8% anual", gbp(k_act["ventas"]), ant(lambda k: gbp(k["ventas"]))),
        ("Margen bruto %", "Σ gross_margin / Σ sales_amount", f"≥ {meta_margen_pct():.1f}% (+{MEJORA_MARGEN_PP} p.p.)",
         pct(k_act["margen_pct"]), ant(lambda k: pct(k["margen_pct"]))),
        ("Margen bruto (£)", "Σ quantity × (unit_price − unit_cost)", "Crecer ≥ ventas", gbp(k_act["margen"]), ant(lambda k: gbp(k["margen"]))),
        ("Ticket medio", "Ventas / nº de tickets", f"≥ {gbp(k_act['ticket_medio'] * 1.05, 2)} (+5%)",
         gbp(k_act["ticket_medio"], 2), ant(lambda k: gbp(k["ticket_medio"], 2))),
        ("Unidades por ticket (UPT)", "Σ quantity / nº de tickets", f"≥ {k_act['upt'] * 1.05:.2f} (+5%)",
         f"{k_act['upt']:.2f}", ant(lambda k: f"{k['upt']:.2f}")),
        ("Clientes activos", "Clientes distintos con compra en el periodo", "Crecer ≥ 5%", f"{k_act['clientes']:,}",
         ant(lambda k: f"{k['clientes']:,}")),
        ("Ventas por pie²", "Ventas tienda / square_footage", f"Todas ≥ mediana ({gbp(v_ft2.median())}/pie²)",
         f"{gbp(v_ft2.min())} – {gbp(v_ft2.max())}", "—"),
        ("Contribución por tienda", "Margen − personal − costo del local", "> 0 en todas las tiendas", "ver Fase 4", "—"),
        ("% ventas online", "Ventas canal Online / ventas totales", "Seguimiento", pct(online_pct), "—"),
    ], columns=["KPI", "Fórmula", "Meta", f"Valor {ANIO_REF}", f"Valor {ANIO_REF - 1}"])
    st.dataframe(tabla, width="stretch", hide_index=True)
    if not hay_ant:
        st.caption(f"No hay datos de {ANIO_REF - 1}: las metas se fijan sobre la línea base de {ANIO_REF}.")


def pagina_fase2():
    t = cargar_tablas()
    st.title("Fase 2 · Construcción y organización de los datos")
    st.caption("Materia: Data Warehousing")

    tabs = st.tabs(["2.1 Fuentes", "2.2 Integración y limpieza (ETL)", "2.3 Modelo de datos", "2.4 Explorador del DW"])
    with tabs[0]:
        conteos = {n: f"{len(v):,}" for n, v in t.items()}
        st.markdown(f"""
**Fuente principal:** extracción del sistema transaccional (TPS) en archivos CSV (carpeta `archive/`).
`etl_archive.py` los limpia, asigna claves subrogadas y carga el modelo estrella:

| Archivo del TPS (origen) | Clave natural | Destino en el DW | Filas en el DW |
|---|---|---|---|
| `customers_master.csv` | `customer_id` | `dim_cliente` | {conteos["dim_cliente"]} |
| `products_catalog.csv` + `product_categories.csv` | `product_id` | `dim_producto` | {conteos["dim_producto"]} |
| `supplier_directory.csv` | `supplier_id` | `dim_proveedor` | {conteos["dim_proveedor"]} |
| `store_locations.csv` | `store_id` | `dim_tienda` | {conteos["dim_tienda"]} |
| `staff_records.csv` | `staff_id` | `dim_empleado` | {conteos["dim_empleado"]} |
| `sales_raw_oltp.csv` (columna `payment_method`) | nombre del método | `dim_metodo_pago` | {conteos["dim_metodo_pago"]} |
| `sales_raw_oltp.csv` (una línea por `txn_id`) | `txn_id` → `sale_id`, `sale_detail_id` | `fact_ventas` | {conteos["fact_ventas"]} |
| `event_time` de la venta | — | `dim_tiempo` (granularidad mensual, `AAAAMM`) | {conteos["dim_tiempo"]} |

El OLTP no trae el precio de cada transacción: el ETL toma `retail_price` y `unit_cost` del catálogo de productos.

**Fuentes complementarias propuestas:** los objetivos de ventas por tienda (Excel de Finanzas), el costo de
arriendo y de personal por tienda (ERP / RR. HH.) y los datos de campañas de marketing (CRM).
""")
    with tabs[1]:
        st.subheader("Flujo ETL en SSIS")
        st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  TPS [label="TPS\\ndw_elite_retail_uk", shape=cylinder, fillcolor="#dbe8f7"];
  STG [label="Extracción\\n(OLE DB Source)"];
  LIM [label="Limpieza\\n• TRIM / mayúsculas\\n• nulos → 'Desconocido'\\n• validar email\\n• quitar duplicados"];
  DIM [label="Carga de dimensiones\\nTipo 1 (Lookup +\\nUPDATE / INSERT)"];
  LKP [label="Lookup de claves\\nnaturales → subrogadas"];
  FACT [label="Carga incremental\\nfact_ventas\\n(sale_detail_id nuevo)"];
  DW [label="DW_Elite_Retail_Destino", shape=cylinder, fillcolor="#d8f0e0"];
  BI [label="Dashboard BI\\n(Python / Streamlit)", fillcolor="#fdf1d6"];
  TPS -> STG -> LIM -> DIM -> DW; LIM -> LKP -> FACT -> DW; DW -> BI;
}""")
        st.subheader("Reglas de calidad aplicadas (evaluadas sobre el DW)")
        cli, f = t["dim_cliente"], t["fact_ventas"]
        dims = {"tiempo_key": "dim_tiempo", "cliente_key": "dim_cliente", "producto_key": "dim_producto",
                "proveedor_key": "dim_proveedor", "tienda_key": "dim_tienda", "empleado_key": "dim_empleado",
                "metodo_pago_key": "dim_metodo_pago"}
        huerfanos = sum((~f[k].isin(t[d][k])).sum() for k, d in dims.items())
        tk = t["dim_tiempo"]
        checks = pd.DataFrame([
            ("Clientes con teléfono nulo", int(cli.phone.isna().sum()), "Imputar 'Sin dato' (no bloquea la carga)"),
            ("Clientes con género nulo", int(cli.gender.isna().sum()), "Imputar 'No especificado'"),
            ("Emails inválidos (sin '@')", int((~cli.email.fillna("").str.contains("@")).sum()), "Marcar como NULL y avisar a CRM"),
            ("Clientes duplicados (customer_id)", int(cli.customer_id.duplicated().sum()), "Restricción UNIQUE UQ_dim_cliente_customer"),
            ("Líneas duplicadas (sale_detail_id)", int(f.sale_detail_id.duplicated().sum()), "UNIQUE + carga incremental"),
            ("Líneas con cantidad ≤ 0", int((f.quantity <= 0).sum()), "CHECK CK_fact_ventas_quantity"),
            ("Líneas con precio o costo negativo", int(((f.unit_price < 0) | (f.unit_cost < 0)).sum()), "CHECK CK_fact_ventas_prices"),
            ("Líneas vendidas bajo el costo", int((f.unit_price < f.unit_cost).sum()), "Alerta de negocio (no es un error)"),
            ("Claves foráneas huérfanas", int(huerfanos), "FOREIGN KEY + Lookup sin coincidencia → fila 'Desconocido'"),
            ("Clientes registrados después de la última venta del DW",
             int((pd.to_datetime(cli.registration_date, errors="coerce") >
                  pd.Timestamp(f"{int(tk['año'].max())}-12-31")).sum()), "Fecha incoherente: revisar en el origen"),
            ("tiempo_key ≠ año×100+mes", int((tk.tiempo_key != tk["año"] * 100 + tk.mes).sum()), "CHECK CK_dim_tiempo_key"),
        ], columns=["Regla", "Registros afectados", "Tratamiento"])
        st.dataframe(checks, width="stretch", hide_index=True)
        st.subheader("Control de calidad registrado por el ETL (`etl_calidad`)")
        with sqlite3.connect(DB_PATH) as con:
            st.dataframe(pd.read_sql("SELECT * FROM etl_calidad", con), width="stretch", hide_index=True)
        st.caption("El flujo de arriba es el diseño para SSIS; en este proyecto el mismo flujo lo ejecuta "
                   "`etl_archive.py` (pandas) y deja el resultado en SQLite y en `data/csv/` para cargarlo en SQL Server.")
        st.info("Las dimensiones son **tipo 1** (se sobrescriben sin historial, sin SCD2). Por eso, si un cliente "
                "cambia de nivel de lealtad, sus ventas antiguas se ven con el nivel actual. Si se necesita "
                "historial, se recomienda pasar `dim_cliente` a SCD tipo 2.")

    with tabs[2]:
        st.subheader("Modelo estrella")
        st.graphviz_chart("""
digraph {
  graph [layout=neato, overlap=false]; node [shape=record, style=filled, fontname="Helvetica", fontsize=10];
  F [label="{fact_ventas|venta_key (PK)\\lsale_id, sale_detail_id\\l7 claves foráneas\\l|quantity, unit_price, unit_cost\\lsales_amount, cost_amount\\lgross_margin, line_count\\l}", fillcolor="#fde2c8", pos="0,0!"];
  T [label="{dim_tiempo|tiempo_key (AAAAMM)\\lmes, nombre_mes\\lsemestre, año\\l}", fillcolor="#dbe8f7", pos="-4,2!"];
  C [label="{dim_cliente|cliente_key\\lcustomer_id\\lciudad, género, nacimiento\\lloyalty_tier_name\\l}", fillcolor="#dbe8f7", pos="0,3!"];
  P [label="{dim_producto|producto_key\\lproduct_id, sku, marca\\lcategory, department\\l}", fillcolor="#dbe8f7", pos="4,2!"];
  V [label="{dim_proveedor|proveedor_key\\lsupplier_id, país\\lcredit_limit, payment_terms\\l}", fillcolor="#dbe8f7", pos="4.5,-1.5!"];
  S [label="{dim_tienda|tienda_key\\lstore_id, tipo, región\\lsquare_footage\\l}", fillcolor="#dbe8f7", pos="0,-3!"];
  E [label="{dim_empleado|empleado_key\\lstaff_id, job_title\\lis_full_time\\l}", fillcolor="#dbe8f7", pos="-4.5,-1.5!"];
  M [label="{dim_metodo_pago|metodo_pago_key\\lpayment_method_name\\l}", fillcolor="#dbe8f7", pos="-5,0.4!"];
  T -> F; C -> F; P -> F; V -> F; S -> F; E -> F; M -> F;
}""")
        st.markdown("""
- **Granularidad:** una fila por **línea de venta** (`sale_detail_id`). La dimensión tiempo es **mensual**.
- **Medidas aditivas:** `quantity`, `sales_amount`, `cost_amount`, `gross_margin` y `line_count`. Son columnas
  calculadas `PERSISTED` en SQL Server.
- **Medidas no aditivas** (se calculan en BI): margen %, ticket medio, UPT y ventas por pie² (`square_footage` está en pies²).
- **Índices:** sobre `tiempo_key`, `producto_key` y `tienda_key`, las dimensiones por las que más se filtra.
""")
        conteo = pd.DataFrame({"Tabla": list(t), "Registros": [len(v) for v in t.values()]})
        st.dataframe(conteo, hide_index=True)

    with tabs[3]:
        tabla = st.selectbox("Tabla", list(t))
        st.dataframe(t[tabla].head(200), width="stretch", hide_index=True)
        st.subheader("Consultas SQL de ejemplo")
        consultas = {
            "Ventas y margen por año y semestre": """SELECT t.[año], t.semestre,
       SUM(f.sales_amount) AS ventas,
       SUM(f.gross_margin) AS margen,
       ROUND(100.0 * SUM(f.gross_margin) / SUM(f.sales_amount), 2) AS margen_pct
FROM fact_ventas f
JOIN dim_tiempo t ON t.tiempo_key = f.tiempo_key
GROUP BY t.[año], t.semestre
ORDER BY t.[año], t.semestre;""",
            "Top 10 productos por margen": """SELECT p.product_name, p.department,
       SUM(f.quantity) AS unidades,
       SUM(f.gross_margin) AS margen
FROM fact_ventas f
JOIN dim_producto p ON p.producto_key = f.producto_key
GROUP BY p.product_name, p.department
ORDER BY margen DESC
LIMIT 10;  -- en SQL Server: SELECT TOP 10 ...""",
            "Ventas por pie² por tienda": """SELECT s.store_name, s.store_type, s.square_footage,
       SUM(f.sales_amount) AS ventas,
       SUM(f.sales_amount) / NULLIF(s.square_footage, 0) AS ventas_ft2
FROM fact_ventas f
JOIN dim_tienda s ON s.tienda_key = f.tienda_key
GROUP BY s.store_name, s.store_type, s.square_footage
ORDER BY ventas_ft2 DESC;""",
            "Ticket medio por nivel de lealtad": """SELECT c.loyalty_tier_name,
       COUNT(DISTINCT f.sale_id) AS tickets,
       SUM(f.sales_amount) / COUNT(DISTINCT f.sale_id) AS ticket_medio
FROM fact_ventas f
JOIN dim_cliente c ON c.cliente_key = f.cliente_key
GROUP BY c.loyalty_tier_name
ORDER BY ticket_medio DESC;""",
        }
        q = st.selectbox("Consulta", list(consultas))
        sql = st.text_area("SQL (puedes editarla)", consultas[q], height=200)
        if st.button("Ejecutar consulta"):
            try:
                # Solo lectura (mode=ro): cualquier INSERT/UPDATE/DELETE/DROP falla con "readonly database"
                with sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True) as con:
                    st.dataframe(pd.read_sql(sql, con), width="stretch", hide_index=True)
            except Exception as e:  # noqa: BLE001
                st.error(f"Error en la consulta: {e}")


def pagina_fase3():
    df = cargar_modelo()
    st.title("Fase 3 · Análisis estadístico y modelización")
    tabs = st.tabs(["3.1 Exploratorio", "3.2 Relaciones y patrones", "3.3 Pruebas estadísticas",
                    "3.4 Regresión y pronóstico", "3.5 Modelización y escenarios"])

    tickets = df.groupby("sale_id").agg(importe=("sales_amount", "sum"), margen=("gross_margin", "sum"),
                                        unidades=("quantity", "sum"), lineas=("line_count", "sum"),
                                        edad=("edad", "first"), tier=("loyalty_tier_name", "first"),
                                        canal=("canal", "first"), store_type=("store_type", "first"),
                                        pago=("payment_method_name", "first"), mes=("mes", "first"),
                                        anio=("año", "first")).reset_index()
    tickets["margen_pct"] = 100 * tickets.margen / tickets.importe

    with tabs[0]:
        st.caption("Materia: Métodos y Programas Estadísticos para Ciencia de Datos IV")
        st.subheader("Estadística descriptiva por ticket")
        st.dataframe(tickets[["importe", "margen", "margen_pct", "unidades", "lineas", "edad"]].describe().T
                     .style.format("{:,.2f}"), width="stretch")
        c1, c2 = st.columns(2)
        fig = px.histogram(tickets, x="importe", nbins=60, title="Distribución del importe por ticket (£)",
                           marginal="box", color_discrete_sequence=[COLORES[0]])
        c1.plotly_chart(fig, width="stretch")
        asim = stats.skew(tickets.importe)
        forma = ("muy sesgada a la derecha (pocos tickets muy grandes): conviene usar la mediana o el logaritmo"
                 if asim > 1 else "moderadamente sesgada a la derecha" if asim > 0.5 else
                 "aproximadamente simétrica" if asim > -0.5 else "sesgada a la izquierda")
        c1.caption(f"Asimetría = {asim:.2f}: distribución {forma}. Media {gbp(tickets.importe.mean(), 2)}, "
                   f"mediana {gbp(tickets.importe.median(), 2)}.")
        fig = px.box(tickets, x="tier", y="importe", color="tier", points=False, log_y=True,
                     category_orders={"tier": ["Bronze", "Silver", "Gold", "Platinum"]},
                     title="Importe del ticket por nivel de lealtad (escala log)")
        c2.plotly_chart(fig, width="stretch")
        mens = resumen_por(df, ["fecha"])
        fig = px.line(mens, x="fecha", y=["ventas", "margen"], markers=True, title="Serie mensual de ventas y margen (£)")
        st.plotly_chart(fig, width="stretch")
        por_mes = resumen_por(df, ["mes", "nombre_mes"]).sort_values("ventas")
        dias = pd.Series({m: pd.Period(f"{ANIO_REF}-{m:02d}").days_in_month for m in range(1, 13)})
        por_dia = (por_mes.set_index("mes").ventas / dias.reindex(por_mes.mes).values)
        cv = 100 * por_mes.ventas.std() / por_mes.ventas.mean()
        st.caption(f"Mes de mayores ventas: **{por_mes.iloc[-1].nombre_mes}**; de menores: **{por_mes.iloc[0].nombre_mes}** "
                   f"(diferencia {var_pct(por_mes.iloc[-1].ventas, por_mes.iloc[0].ventas):.1f}%). Coeficiente de "
                   f"variación mensual = {cv:.1f}%" +
                   (f": la estacionalidad es débil; ajustando por los días de cada mes, la venta diaria varía solo "
                    f"{100 * por_dia.std() / por_dia.mean():.1f}%." if cv < 5 else ": hay estacionalidad marcada."))

    with tabs[1]:
        st.subheader("Matriz de correlación (nivel ticket)")
        vars_corr = [c for c in ["importe", "margen", "margen_pct", "unidades", "lineas", "edad", "mes"]
                     if tickets[c].nunique() > 1]  # se excluyen las constantes (p. ej. 1 línea por ticket)
        corr = tickets[vars_corr].corr(method="spearman")
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Correlación de Spearman")
        st.plotly_chart(fig, width="stretch")
        r_u, r_e = corr.loc["importe", "unidades"], corr.loc["importe", "edad"]

        def fuerza(r):
            return "fuerte" if abs(r) >= 0.7 else "moderada" if abs(r) >= 0.4 else "débil" if abs(r) >= 0.1 else "nula"
        st.markdown(f"""
- Importe vs. **unidades**: ρ = {r_u:.2f} (correlación {fuerza(r_u)}).""" +
                    (" Vender más unidades por ticket (venta cruzada) es la palanca directa." if r_u >= 0.4 else "") + f"""
- Importe vs. **edad**: ρ = {r_e:.2f} (correlación {fuerza(r_e)}).""" +
                    (" No conviene segmentar solo por edad." if abs(r_e) < 0.1 else "") +
                    ("" if "lineas" in vars_corr else "\n- Cada ticket tiene una sola línea en el TPS, así que *líneas* "
                     "no se incluye en la matriz."))
        c1, c2 = st.columns(2)
        heat = resumen_por(df, ["department", "nombre_mes", "mes"]).sort_values("mes")
        fig = px.density_heatmap(heat, x="nombre_mes", y="department", z="ventas", histfunc="sum",
                                 title="Estacionalidad por departamento (ventas £)", color_continuous_scale="Blues")
        c1.plotly_chart(fig, width="stretch")
        canal = resumen_por(df, ["año", "canal"])
        fig = px.bar(canal, x="año", y="ventas", color="canal", barmode="group", text_auto=".2s",
                     title="Ventas por canal y año")
        c2.plotly_chart(fig, width="stretch")

    with tabs[2]:
        st.subheader("Pruebas de hipótesis (α = 0,05)")
        grupos = [g.importe.values for _, g in tickets.groupby("tier")]
        f_stat, p_anova = stats.f_oneway(*grupos)
        h_stat, p_kw = stats.kruskal(*grupos)
        on = tickets[tickets.canal == "Online"].margen_pct
        fi = tickets[tickets.canal != "Online"].margen_pct
        t_stat, p_t = stats.ttest_ind(on, fi, equal_var=False)
        cont = pd.crosstab(tickets.store_type, tickets.pago)
        chi2, p_chi, gl, _ = stats.chi2_contingency(cont)
        v_cramer = np.sqrt(chi2 / (cont.values.sum() * (min(cont.shape) - 1)))
        # Margen % del año de referencia frente al primer año anterior disponible (si existe)
        anio_base = int(tickets.anio.min())
        if anio_base < ANIO_REF:
            t2, p_t2 = stats.ttest_ind(tickets[tickets.anio == ANIO_REF].margen_pct,
                                       tickets[tickets.anio == anio_base].margen_pct, equal_var=False)
            h_t2 = f"El margen % de {ANIO_REF} es igual al de {anio_base}"
        else:  # un solo año: se compara el 2.º semestre con el 1.º
            ref_t = tickets[tickets.anio == ANIO_REF]
            t2, p_t2 = stats.ttest_ind(ref_t[ref_t.mes > 6].margen_pct, ref_t[ref_t.mes <= 6].margen_pct, equal_var=False)
            h_t2 = f"El margen % del 2.º semestre de {ANIO_REF} es igual al del 1.º"

        def concl(p):
            return "✅ Se rechaza H₀" if p < 0.05 else "❌ No se rechaza H₀"

        res = pd.DataFrame([
            ("ANOVA de un factor", "El ticket medio es igual en todos los niveles de lealtad", f"F = {f_stat:.2f}", p_anova, concl(p_anova)),
            ("Kruskal-Wallis (no paramétrica)", "Igual distribución del ticket entre niveles", f"H = {h_stat:.2f}", p_kw, concl(p_kw)),
            ("t de Welch", "El margen % es igual en Online y en tienda física", f"t = {t_stat:.2f}", p_t, concl(p_t)),
            ("t de Welch", h_t2, f"t = {t2:.2f}", p_t2, concl(p_t2)),
            ("Chi-cuadrado de independencia", "El método de pago es independiente del tipo de tienda",
             f"χ² = {chi2:.0f}, gl = {gl}, V de Cramér = {v_cramer:.2f}", p_chi, concl(p_chi)),
        ], columns=["Prueba", "Hipótesis nula (H₀)", "Estadístico", "p-valor", "Conclusión"])
        st.dataframe(res.style.format({"p-valor": "{:.2e}"}), width="stretch", hide_index=True)
        medias = tickets.groupby("tier").importe.agg(["mean", "median", "count"]).reindex(["Bronze", "Silver", "Gold", "Platinum"])
        st.dataframe(medias.rename(columns={"mean": "Media £", "median": "Mediana £", "count": "Tickets"})
                     .style.format("{:,.2f}"), width="stretch")
        # Lealtad: las pruebas comparan el IMPORTE por ticket (no unidades); el texto sale de los resultados.
        if p_anova < 0.05 and p_kw < 0.05:
            m = medias["mean"].dropna()
            lealtad_txt = (f"El nivel de lealtad **sí** influye en el **importe por ticket** (ANOVA y Kruskal-Wallis, "
                           f"p < 0,05): el ticket medio va de £{m.min():,.2f} ({m.idxmin()}) a £{m.max():,.2f} "
                           f"({m.idxmax()}). Esto justifica invertir en subir a los clientes de nivel.")
        else:
            m = medias["mean"].dropna()
            lealtad_txt = (f"El nivel de lealtad **no** influye en el **importe por ticket** (ANOVA p = {p_anova:.2f}, "
                           f"Kruskal-Wallis p = {p_kw:.2f}): el ticket medio va de £{m.min():,.2f} a £{m.max():,.2f}. "
                           "El programa de fidelización no está generando mayor gasto.")
        # Pago: métodos exclusivos de cada canal, calculados con los datos (no escritos a mano).
        canal_pago = pd.crosstab(tickets.canal, tickets.pago)
        excl = {c: [mp for mp in canal_pago.columns
                    if canal_pago.loc[c, mp] > 0 and canal_pago.drop(index=c)[mp].sum() == 0]
                for c in canal_pago.index}
        partes = [f"solo en {c}: {', '.join(v)}" for c, v in excl.items() if v]
        exclusivos = ("Métodos " + "; ".join(partes) + ". El resto de los métodos se usa en ambos canales.") if partes \
            else "Ningún método de pago es exclusivo de un canal."
        pago_txt = (f"El método de pago {'depende' if p_chi < 0.05 else 'no depende de forma significativa'} "
                    f"del tipo de tienda (Chi², p = {p_chi:.2f}, V de Cramér = {v_cramer:.3f}). {exclusivos}" +
                    (" Esto sirve para negociar las comisiones de pago por canal." if p_chi < 0.05 else ""))
        m_on, m_fi = on.mean(), fi.mean()
        canal_txt = (f"El margen % por ticket {'sí' if p_t < 0.05 else 'no'} difiere entre Online ({m_on:.1f}%) y "
                     f"tienda física ({m_fi:.1f}%) (t de Welch, p = {p_t:.2f}).")
        periodo = h_t2.replace("El margen % ", "").replace(" es igual al", " frente al")
        margen_txt = (f"El margen % {periodo} **cambió de forma significativa** (p = {p_t2:.2e}): no es ruido."
                      if p_t2 < 0.05 else
                      f"El margen % {periodo} **no cambió de forma significativa** (p = {p_t2:.2f}): es estable.")
        st.markdown(f"""
**Interpretación**
- {lealtad_txt}
- {canal_txt}
- {margen_txt}
- {pago_txt}
""")

    with tabs[3]:
        st.subheader("Regresión lineal: tendencia + estacionalidad mensual")
        mens = resumen_por(df, ["año", "mes", "fecha"]).sort_values("fecha").reset_index(drop=True)
        mens["t"] = np.arange(len(mens))
        # Con menos de 24 meses las 11 dummies de mes + tendencia dejan el modelo sin grados de libertad
        # (ajuste perfecto, sin residuos): en ese caso solo se estima la tendencia.
        con_estacionalidad = len(mens) >= 24
        X = (pd.get_dummies(mens.mes.astype(str), prefix="m", drop_first=True) if con_estacionalidad
             else pd.DataFrame(index=mens.index)).assign(t=mens.t).astype(float)
        modelo = LinearRegression().fit(X, mens.ventas)
        r2 = modelo.score(X, mens.ventas)
        mens["ajuste"] = modelo.predict(X)
        fut = pd.DataFrame({"mes": list(range(1, 13)), "t": np.arange(len(mens), len(mens) + 12)})
        fut["fecha"] = pd.to_datetime([f"{ANIO_REF + 1}-{m}-01" for m in fut.mes])
        Xf = pd.get_dummies(fut.mes.astype(str), prefix="m").reindex(columns=X.columns.drop("t"), fill_value=0) \
            .assign(t=fut.t).astype(float).reindex(columns=X.columns)
        fut["pronostico"] = modelo.predict(Xf)
        resid_sd = np.std(mens.ventas - mens.ajuste, ddof=X.shape[1] + 1)
        fig = go.Figure()
        fig.add_scatter(x=mens.fecha, y=mens.ventas, name="Real", mode="lines+markers")
        fig.add_scatter(x=mens.fecha, y=mens.ajuste, name="Ajuste del modelo", line=dict(dash="dot"))
        fig.add_scatter(x=fut.fecha, y=fut.pronostico + 1.96 * resid_sd, line=dict(width=0), showlegend=False)
        fig.add_scatter(x=fut.fecha, y=fut.pronostico - 1.96 * resid_sd, fill="tonexty", line=dict(width=0),
                        name="IC 95%", fillcolor="rgba(100,150,250,0.2)")
        fig.add_scatter(x=fut.fecha, y=fut.pronostico, name=f"Pronóstico {ANIO_REF + 1}", mode="lines+markers")
        fig.update_layout(height=420, title="Ventas mensuales: real, ajuste y pronóstico")
        st.plotly_chart(fig, width="stretch")
        c = st.columns(3)
        c[0].metric("R²", f"{r2:.3f}")
        c[1].metric("Tendencia mensual", gbp(modelo.coef_[list(X.columns).index("t")]) + "/mes")
        c[2].metric(f"Ventas pronosticadas {ANIO_REF + 1}", gbp(fut.pronostico.sum()))
        pendiente = modelo.coef_[list(X.columns).index("t")]
        n_obs, n_par = len(mens), X.shape[1] + 1
        f_stat_r = (r2 / (n_par - 1)) / ((1 - r2) / (n_obs - n_par)) if r2 < 1 else np.inf
        p_reg = stats.f.sf(f_stat_r, n_par - 1, n_obs - n_par)
        if con_estacionalidad:
            st.caption("Modelo: ventas = β₀ + β₁·t + Σ γₘ·mesₘ + ε. Las variables dummy de mes capturan la "
                       f"estacionalidad y t, la tendencia (p del modelo = {p_reg:.3f}).")
        else:
            st.caption(f"Modelo: ventas = β₀ + β₁·t + ε (solo hay {n_obs} meses: no alcanzan para estimar 11 efectos "
                       f"de mes). Tendencia {gbp(pendiente)}/mes, p = {p_reg:.3f}: " +
                       ("la tendencia es significativa." if p_reg < 0.05 else
                        "la tendencia **no** es significativa; el pronóstico equivale casi a repetir el promedio mensual."))

    with tabs[4]:
        st.caption("Materia: Modelización Empresarial I")
        st.subheader("Variables empresariales del modelo")
        st.markdown(r"""
| Tipo | Variable | Descripción |
|---|---|---|
| Decisión | $\Delta P_d$ | Cambio % de precio por departamento |
| Decisión | $\Delta C_d$ | Cambio % de costo negociado con proveedores |
| Parámetro | $\varepsilon_d$ | Elasticidad precio de la demanda |
| Parámetro | $g$ | Crecimiento de mercado esperado |
| Resultado | $V, MB, MB\%$ | Ventas, margen bruto y margen % |

**Modelo:** para cada departamento $d$, con los datos de {anio} como base:

$$Q_d' = Q_d\,(1+g)\,(1+\varepsilon_d\,\Delta P_d) \qquad V_d' = Q_d'\,\bar P_d(1+\Delta P_d) \qquad MB_d' = V_d' - Q_d'\,\bar C_d(1+\Delta C_d)$$
""".replace("{anio}", str(ANIO_REF)))
        base = resumen_por(df[df["año"] == ANIO_REF], "department")
        base["P"] = base.ventas / base.unidades
        base["C"] = base.costo / base.unidades
        # La elasticidad del departamento de menor margen es un parámetro único (params()["elasticidad"]), compartido con las
        # alternativas A y A+B de la Fase 4; solo se edita en la Fase 4.3.
        dep_bajo, _ = departamentos_clave()
        elast_def = {d_: -1.0 for d_ in base.department}
        elast_def[dep_bajo] = float(params()["elasticidad"])

        st.subheader("Simulador de escenarios")
        g_obs, g_desc = crecimiento_observado()
        g_def = float(np.clip(round(g_obs * 2) / 2, -10, 15))
        g = st.slider("Crecimiento de mercado g (%)", -10.0, 15.0, g_def, 0.5,
                      help=f"Valor inicial: crecimiento observado ({g_desc}) = {g_obs:+.1f}%.") / 100
        cols = st.columns(len(base))
        ctrl = {}
        for col, (_, r) in zip(cols, base.iterrows()):
            with col:
                st.markdown(f"**{r.department}**")
                ctrl[r.department] = (
                    st.number_input("Δ precio %", -20.0, 20.0, 0.0, 1.0, key=f"p_{r.department}") / 100,
                    st.number_input("Δ costo %", -20.0, 20.0, 0.0, 1.0, key=f"c_{r.department}") / 100,
                    st.number_input("Elasticidad", -4.0, 0.0, elast_def[r.department], 0.1, disabled=True,
                                    key=f"e_{r.department}_{elast_def[r.department]}",
                                    help="Parámetro único: se edita en Fase 4 → 4.3 Evaluación de alternativas.")
                    if r.department == dep_bajo else
                    st.number_input("Elasticidad", -4.0, 0.0, elast_def.get(r.department, -1.0), 0.1, key=f"e_{r.department}"),
                )

        def simular(b, g_, ctrl_):
            s = b.copy()
            s["dP"] = s.department.map(lambda d: ctrl_[d][0])
            s["dC"] = s.department.map(lambda d: ctrl_[d][1])
            s["e"] = s.department.map(lambda d: ctrl_[d][2])
            s["Q2"] = s.unidades * (1 + g_) * (1 + s.e * s.dP)
            s["V2"] = s.Q2 * s.P * (1 + s.dP)
            s["MB2"] = s.V2 - s.Q2 * s.C * (1 + s.dC)
            return s

        s = simular(base, g, ctrl)
        c = st.columns(3)
        c[0].metric("Ventas proyectadas", gbp(s.V2.sum()), f"{var_pct(s.V2.sum(), base.ventas.sum()):+.1f}%")
        c[1].metric("Margen bruto proyectado", gbp(s.MB2.sum()), f"{var_pct(s.MB2.sum(), base.margen.sum()):+.1f}%")
        c[2].metric("Margen %", pct(100 * s.MB2.sum() / s.V2.sum()),
                    f"{100 * s.MB2.sum() / s.V2.sum() - 100 * base.margen.sum() / base.ventas.sum():+.2f} p.p.")

        st.subheader("Escenarios predefinidos")
        # Escenarios anclados al crecimiento observado en los datos (g_obs)
        g0 = g_obs / 100
        esc = {
            "Pesimista": (g0 - 0.02, {d: (0.0, 0.05, elast_def[d]) for d in base.department}),
            "Base (tendencia actual)": (g0, {d: (0.0, 0.0, elast_def[d]) for d in base.department}),
            "Optimista (precio + negociación)": (g0 + 0.01, {d: (0.04 if d != dep_bajo else 0.02,
                                                                 0.0 if d != dep_bajo else -0.04, elast_def[d])
                                                             for d in base.department}),
        }
        filas = []
        for nombre, (g_, c_) in esc.items():
            r = simular(base, g_, c_)
            filas.append((nombre, r.V2.sum(), r.MB2.sum(), 100 * r.MB2.sum() / r.V2.sum()))
        filas.append(("Escenario del simulador", s.V2.sum(), s.MB2.sum(), 100 * s.MB2.sum() / s.V2.sum()))
        esc_df = pd.DataFrame(filas, columns=["Escenario", "ventas", "margen", "margen_pct"])
        st.dataframe(fmt_tabla(esc_df), width="stretch", hide_index=True)
        mp_base = 100 * base.margen.sum() / base.ventas.sum()
        suben = [n for n, _, _, m in filas[:-1] if m > mp_base + 0.005]
        st.markdown(f"""
- **Pesimista:** crecimiento {100 * (g0 - 0.02):+.1f}% (2 p.p. menos que el observado) y los proveedores suben
  los costos un 5% sin que se ajusten los precios.
- **Base:** se mantiene el crecimiento observado ({g_obs:+.1f}%, {g_desc}) con los precios y costos de catálogo de {ANIO_REF}.
- **Optimista:** crecimiento {100 * (g0 + 0.01):+.1f}%, +4% de precio en todos los departamentos salvo {dep_bajo}
  (+2%), y −4% de costo negociado en {dep_bajo}.

Margen % de {ANIO_REF}: **{mp_base:.2f}%**. """ +
                    (f"Escenarios que lo superan: **{', '.join(suben)}**." if suben else
                     "Ningún escenario predefinido lo supera."))


def pagina_fase4():
    df = cargar_modelo()
    st.title("Fase 4 · Análisis financiero y de marketing")
    tabs = st.tabs(["4.1 Indicadores financieros", "4.2 Rentabilidad por tienda", "4.3 Evaluación de alternativas",
                    "4.4 Clientes y mercado", "4.5 Segmentación RFM", "4.6 Oportunidades comerciales"])
    p = params()

    with tabs[0]:
        st.caption("Materia: Dirección Financiera")
        anual = resumen_por(df, "año")
        anual["crec_ventas_pct"] = anual.ventas.pct_change() * 100
        anual["crec_costo_pct"] = anual.costo.pct_change() * 100
        anual["crec_margen_pct"] = anual.margen.pct_change() * 100
        st.subheader("Estado de resultados resumido (nivel margen bruto)")
        st.dataframe(fmt_tabla(anual[["año", "ventas", "costo", "margen", "margen_pct", "crec_ventas_pct",
                                      "crec_costo_pct", "crec_margen_pct"]]), width="stretch", hide_index=True)
        if len(anual) > 1:
            u = anual.iloc[-1]
            st.caption(f"Último año: ventas {u.crec_ventas_pct:+.1f}%, costo de ventas {u.crec_costo_pct:+.1f}% y "
                       f"margen {u.crec_margen_pct:+.1f}%." +
                       (" El costo crece más rápido que las ventas y comprime el margen." if u.crec_costo_pct > u.crec_ventas_pct
                        else " El costo no crece más rápido que las ventas."))
        else:
            mm = resumen_por(df, "fecha").margen_pct
            st.caption(f"Solo hay un año de datos: no se calculan crecimientos. Por mes, el margen bruto se mueve entre "
                       f"{mm.min():.2f}% y {mm.max():.2f}%; el costo de ventas es el {100 - anual.margen_pct.iloc[0]:.1f}% "
                       "de las ventas.")
        c1, c2 = st.columns(2)
        dep = resumen_por(df, ["fecha", "department"])
        fig = px.line(dep, x="fecha", y="margen_pct", color="department", markers=True,
                      title="Margen % mensual por departamento", labels={"margen_pct": "Margen %", "fecha": "Mes"})
        c1.plotly_chart(fig, width="stretch")
        d_ref = df[df["año"] == ANIO_REF]
        fig = px.treemap(resumen_por(d_ref, ["department", "category_name"]), path=["department", "category_name"],
                         values="ventas", color="margen_pct", color_continuous_scale="RdYlGn",
                         title=f"Ventas (tamaño) y margen % (color) por categoría, {ANIO_REF}")
        c2.plotly_chart(fig, width="stretch")

        st.subheader("Proveedores: concentración del costo (Pareto)")
        pv = d_ref.groupby(["company_name", "pais_proveedor", "payment_terms"]).agg(
            costo=("cost_amount", "sum"), margen=("gross_margin", "sum"), ventas=("sales_amount", "sum")).reset_index()
        pv = pv.sort_values("costo", ascending=False)
        pv["acum_pct"] = 100 * pv.costo.cumsum() / pv.costo.sum()
        pv["margen_pct"] = 100 * pv.margen / pv.ventas
        fig = go.Figure()
        fig.add_bar(x=pv.company_name, y=pv.costo, name="Costo (£)")
        fig.add_scatter(x=pv.company_name, y=pv.acum_pct, name="% acumulado", yaxis="y2", mode="lines+markers")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105]), height=400,
                          title=f"Costo de compra por proveedor, {ANIO_REF}")
        st.plotly_chart(fig, width="stretch")
        n80 = int((pv.acum_pct < 80).sum() + 1)
        st.info(f"**{n80} de {len(pv)} proveedores** concentran el 80% del costo. En ellos se debe enfocar la "
                "renegociación (alternativa B).")

    with tabs[1]:
        st.subheader(f"Contribución por tienda, {ANIO_REF}")
        st.caption("El DW no contiene gastos operativos. Se usan **supuestos** editables:")
        c = st.columns(4)
        p["renta_ft2"] = c[0].number_input("Renta anual £/pie²", 0, 2000, p["renta_ft2"], 5)
        p["costo_ft"] = c[1].number_input("Costo anual empleado tiempo completo £", 0, 80000, p["costo_ft"], 1000)
        p["costo_pt"] = c[2].number_input("Costo anual empleado medio tiempo £", 0, 50000, p["costo_pt"], 1000)
        p["costo_online"] = c[3].number_input("Costo anual plataforma online £", 0, 2000000, p["costo_online"], 10000)
        rt = rentabilidad_tiendas(p["renta_ft2"], p["costo_ft"], p["costo_pt"], p["costo_online"])
        fig = px.bar(rt.sort_values("contribucion"), x="contribucion", y="store_name", color="store_type", orientation="h",
                     title="Contribución = margen bruto − personal − local (£)", text_auto=".3s", height=450)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(fmt_tabla(rt[["store_name", "store_type", "region", "ventas", "margen", "margen_pct", "empleados",
                                   "costo_personal", "costo_local", "contribucion", "contribucion_pct", "ventas_ft2"]])
                     .format({"costo_personal": "£{:,.0f}", "costo_local": "£{:,.0f}", "contribucion": "£{:,.0f}",
                              "ventas_ft2": "£{:,.0f}", "empleados": "{:.0f}"}, na_rep="—"),
                     width="stretch", hide_index=True)
        tr = resumen_por(df[df.store_name.isin(rt.store_name.tail(3))], ["fecha", "store_name"])
        fig = px.line(tr, x="fecha", y="ventas", color="store_name", markers=True,
                      title="Ventas mensuales de las 3 tiendas con menor contribución")
        st.plotly_chart(fig, width="stretch")

    with tabs[2]:
        st.subheader("Evaluación financiera de alternativas de decisión")
        with st.expander("⚙️ Supuestos de las alternativas", expanded=False):
            c = st.columns(4)
            p["tasa"] = c[0].number_input("Tasa de descuento %", 0.0, 30.0, float(p["tasa"]), 0.5)
            p["horizonte"] = c[1].number_input("Horizonte (años)", 1, 10, p["horizonte"])
            p["subida_precio"] = c[2].number_input("A: subida de precio %", 0, 20, p["subida_precio"])
            p["elasticidad"] = c[3].number_input(f"Elasticidad {departamentos_clave()[0]} (A, A+B y simulador F3)", -4.0, 0.0,
                                                 float(p["elasticidad"]), 0.1)
            c = st.columns(4)
            p["baja_costo"] = c[0].number_input("B: reducción de costo %", 0, 20, p["baja_costo"])
            p["transferencia"] = c[1].number_input("C: % de margen transferido", 0, 100, p["transferencia"])
            p["migracion"] = c[2].number_input("D: % de clientes Silver migrados", 0, 100, p["migracion"])
            p["incentivo"] = c[3].number_input("D: incentivo £/cliente/año", 0, 200, p["incentivo"])
            c = st.columns(6)
            p["uplift_belleza"] = c[0].number_input("E: aumento de ventas %", 0, 50, p["uplift_belleza"])
            for i, letra in enumerate("ABCDE"):
                p[f"inv_{letra}"] = c[i + 1].number_input(f"Inversión {letra} £", 0, 500000, p[f"inv_{letra}"], 5000)
        alt = evaluar_alternativas(p)
        st.dataframe(alt.style.format({"inversion": "£{:,.0f}", "impacto_anual": "£{:,.0f}", "VAN": "£{:,.0f}",
                                       "payback_anios": "{:.2f}", "ROI_pct": "{:.0f}%"}, na_rep="—")
                     .map(lambda v: f"color: {'#1a7f37' if v > 0 else '#cf222e'}; font-weight: bold", subset=["VAN"]),
                     width="stretch", hide_index=True)
        fig = px.bar(alt.sort_values("VAN"), x="VAN", y="alternativa", orientation="h", color="VAN",
                     color_continuous_scale="RdYlGn", title=f"VAN a {p['horizonte']} años, tasa {p['tasa']}%")
        st.plotly_chart(fig, width="stretch")
        # Sensibilidad: el supuesto vigente frente a una elasticidad más alta (-1.8)
        st.markdown(f"**Sensibilidad a la elasticidad de {departamentos_clave()[0]}** (supuesto vigente vs. −1,8)")
        filas_e = []
        for e in dict.fromkeys([float(p["elasticidad"]), -1.8]):
            a_e = evaluar_alternativas({**p, "elasticidad": e}).set_index("codigo")
            for cod in ("A", "A+B"):
                filas_e.append((e, a_e.loc[cod, "alternativa"], a_e.loc[cod, "impacto_anual"], a_e.loc[cod, "VAN"]))
        st.dataframe(pd.DataFrame(filas_e, columns=["elasticidad", "alternativa", "impacto_anual", "VAN"])
                     .style.format({"elasticidad": "{:.1f}", "impacto_anual": "£{:,.0f}", "VAN": "£{:,.0f}"}),
                     width="stretch", hide_index=True)
        st.markdown(f"""
**Impacto financiero.** El VAN se calcula como $VAN = -I_0 + \\sum_{{t=1}}^{{{p['horizonte']}}}
\\frac{{\\Delta MB}}{{(1+r)^t}}$. Una alternativa es viable si su VAN es mayor que 0. La Fase 5 elige la
**combinación óptima** de alternativas con un presupuesto limitado.
""")

    rfm, inercias = segmentacion_rfm()
    with tabs[3]:
        st.caption("Materia: Dirección de Marketing")
        d_ref = df[df["año"] == ANIO_REF]
        c1, c2 = st.columns(2)
        tier = d_ref.groupby("loyalty_tier_name").agg(clientes=("customer_id", "nunique"), ventas=("sales_amount", "sum"),
                                                      margen=("gross_margin", "sum")).reindex(["Bronze", "Silver", "Gold", "Platinum"]).reset_index()
        tier["gasto_por_cliente"] = tier.ventas / tier.clientes
        tier["pct_clientes"] = 100 * tier.clientes / tier.clientes.sum()
        tier["pct_ventas"] = 100 * tier.ventas / tier.ventas.sum()
        fig = px.bar(tier.melt(id_vars="loyalty_tier_name", value_vars=["pct_clientes", "pct_ventas"]),
                     x="loyalty_tier_name", y="value", color="variable", barmode="group", text_auto=".1f",
                     title="% de clientes vs. % de ventas por nivel de lealtad", labels={"value": "%"})
        c1.plotly_chart(fig, width="stretch")
        edad = resumen_por(d_ref, ["grupo_edad", "gender"])
        fig = px.bar(edad, x="grupo_edad", y="ventas", color="gender", title="Ventas por grupo de edad y género")
        c2.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        ciu = resumen_por(d_ref, "ciudad_cliente").sort_values("ventas", ascending=False)
        fig = px.bar(ciu, x="ciudad_cliente", y="ventas", title="Ventas por ciudad del cliente", color="margen_pct",
                     color_continuous_scale="Blues")
        c1.plotly_chart(fig, width="stretch")
        pago = resumen_por(df, ["año", "payment_method_name"])
        fig = px.bar(pago, x="año", y="part_ventas_pct", color="payment_method_name",
                     title="Mix de métodos de pago (% de ventas)")
        c2.plotly_chart(fig, width="stretch")
        st.dataframe(tier.style.format({"ventas": "£{:,.0f}", "margen": "£{:,.0f}", "gasto_por_cliente": "£{:,.0f}",
                                        "pct_clientes": "{:.1f}%", "pct_ventas": "{:.1f}%"}),
                     width="stretch", hide_index=True)

    with tabs[4]:
        st.subheader("Segmentación RFM con K-Means")
        st.markdown("**R**ecencia (meses desde la última compra), **F**recuencia (nº de tickets) y **M**onto (£). "
                    "Las variables se transforman con logaritmo y se estandarizan antes de agrupar.")
        c1, c2 = st.columns([1, 2])
        fig = px.line(x=list(range(2, 9)), y=inercias, markers=True, title="Método del codo",
                      labels={"x": "k", "y": "Inercia"})
        c1.plotly_chart(fig, width="stretch")
        fig = px.scatter(rfm.assign(margen_pos=rfm.margen.clip(lower=0.1)), x="frecuencia", y="monetario", color="segmento", size="margen_pos", size_max=12,
                         hover_data=["recencia_meses", "tier"], log_y=True, title="Clientes por segmento")
        c2.plotly_chart(fig, width="stretch")
        seg = rfm.groupby("segmento").agg(clientes=("customer_id", "count"), recencia_media=("recencia_meses", "mean"),
                                          frecuencia_media=("frecuencia", "mean"), gasto_medio=("monetario", "mean"),
                                          margen_total=("margen", "sum")).reset_index()
        seg["pct_margen"] = 100 * seg.margen_total / seg.margen_total.sum()
        seg = seg.sort_values("gasto_medio", ascending=False)
        acciones = {"Campeones": "Programa VIP, lanzamientos exclusivos, referidos",
                    "Leales": "Venta cruzada y ascenso de nivel (Silver → Gold)",
                    "Potenciales": "Cupones de segunda compra y recomendaciones personalizadas",
                    "En riesgo": "Campaña de reactivación (win-back) con incentivo limitado"}
        seg["acción sugerida"] = seg.segmento.map(acciones).fillna("Seguimiento")
        st.dataframe(seg.style.format({"recencia_media": "{:.1f}", "frecuencia_media": "{:.1f}", "gasto_medio": "£{:,.0f}",
                                       "margen_total": "£{:,.0f}", "pct_margen": "{:.1f}%"}),
                     width="stretch", hide_index=True)

    with tabs[5]:
        d_ref = df[df["año"] == ANIO_REF]
        d_act, d_base, etiqueta = comparacion_periodos(df)
        cat = resumen_por(d_act, ["department", "category_name"])
        cat_ant = resumen_por(d_base, ["category_name"])[["category_name", "ventas"]].rename(columns={"ventas": "ventas_ant"})
        cat = cat.merge(cat_ant, on="category_name")
        cat["crec_pct"] = 100 * (cat.ventas / cat.ventas_ant - 1)
        fig = px.scatter(cat, x="crec_pct", y="margen_pct", size="ventas", color="department", text="category_name",
                         title="Matriz de oportunidad: crecimiento vs. margen por categoría",
                         labels={"crec_pct": f"Crecimiento {etiqueta} (%)", "margen_pct": "Margen %"},
                         height=520)
        fig.add_hline(y=cat.margen_pct.median(), line_dash="dot")
        fig.add_vline(x=cat.crec_pct.median(), line_dash="dot")
        fig.update_traces(textposition="top center", textfont_size=9)
        st.plotly_chart(fig, width="stretch")
        en_riesgo = seg.loc[seg.segmento == "En riesgo", "clientes"].sum()
        def pct_online(d):
            return 100 * d[d.canal == "Online"].sales_amount.sum() / d.sales_amount.sum()
        online, online_base = pct_online(d_act), pct_online(d_base)
        estrellas = cat[(cat.margen_pct >= cat.margen_pct.median()) & (cat.crec_pct >= cat.crec_pct.median())]
        cat_ref = resumen_por(d_ref, "category_name").sort_values("margen_pct")
        peor, mayor_venta = cat_ref.iloc[0], cat_ref.sort_values("ventas").iloc[-1]
        gasto_tier = d_ref.groupby(["loyalty_tier_name", "customer_id"]).sales_amount.sum().groupby(level=0).mean()
        if {"Silver", "Gold"} <= set(gasto_tier.index):
            dif = var_pct(gasto_tier["Gold"], gasto_tier["Silver"])
            lealtad = (f"un cliente Gold gasta {dif:+.1f}% frente a uno Silver en {ANIO_REF} "
                       f"({gbp(gasto_tier['Gold'])} vs {gbp(gasto_tier['Silver'])})." +
                       (" Escalar el ascenso de nivel." if dif > 5 else
                        " La diferencia es mínima: el programa debe rediseñarse con beneficios que cambien el comportamiento "
                        "de compra antes de invertir en ascensos."))
        else:
            lealtad = "no hay clientes Silver y Gold para comparar."
        st.markdown(f"""
**Oportunidades comerciales identificadas** (crecimiento medido como {etiqueta})
1. **Impulsar las categorías de alto margen y crecimiento** (cuadrante superior derecho): """ +
                    (", ".join(f"{r.category_name} ({r.margen_pct:.1f}%, {r.crec_pct:+.1f}%)" for r in estrellas.itertuples())
                     or "ninguna categoría está a la vez sobre la mediana de margen y de crecimiento") + f""".
2. **{peor.category_name}** es la categoría de menor margen ({peor.margen_pct:.1f}%): revisar precios y costos con sus
   proveedores. La de mayores ventas es **{mayor_venta.category_name}** ({mayor_venta.part_ventas_pct:.1f}% del total).
3. **Programa de lealtad:** {lealtad}
4. **Reactivar a {en_riesgo:,} clientes "En riesgo"** con campañas de *win-back*.
5. **Canal online** = {online:.1f}% de las ventas ({online - online_base:+.2f} p.p. frente al periodo base).
""")


def pagina_fase5():
    df = cargar_modelo()
    st.title("Fase 5 · Optimización y toma de decisiones")
    st.caption("Materia: Optimización Empresarial I")
    tabs = st.tabs(["5.1 Mix óptimo de compras (PL)", "5.2 Cartera óptima de iniciativas (PLE)", "5.3 Decisión"])

    d_ref = df[df["año"] == ANIO_REF]
    cat = d_ref.groupby(["department", "category_name"]).agg(
        unidades=("quantity", "sum"), ventas=("sales_amount", "sum"), costo=("cost_amount", "sum"),
        peso=("weight_kg", "mean")).reset_index()
    cat["precio_u"] = cat.ventas / cat.unidades
    cat["costo_u"] = cat.costo / cat.unidades
    cat["margen_u"] = cat.precio_u - cat.costo_u

    with tabs[0]:
        st.subheader("Definición del problema de decisión")
        st.markdown(r"""
¿**Cuántas unidades comprar de cada categoría** para el próximo año, de modo que se **maximice el margen
bruto** con un presupuesto de compras limitado?

**Variables:** $x_c$ = unidades a comprar de la categoría $c$.

**Función objetivo:** $\max Z = \sum_c (p_c - k_c)\,x_c$

**Restricciones**
- Presupuesto: $\sum_c k_c\,x_c \le B$
- Demanda máxima: $x_c \le D_c\,(1+g)$. No se compra más de lo que el mercado absorbe.
- Surtido mínimo: $x_c \ge s\cdot D_c$. Se mantiene el nivel de servicio en todas las categorías.
- Capacidad logística: $\sum_c w_c\,x_c \le W$ (kg)
- Límite por departamento: $\sum_{c\in d} k_c x_c \le \alpha_d\,B$. Diversifica el riesgo.
- No negatividad: $x_c \ge 0$
""")
        presup_actual = cat.costo.sum()
        peso_actual = (cat.peso * cat.unidades).sum()
        c = st.columns(5)
        B_def = int(round(presup_actual * 1.05, -4))
        B = c[0].number_input("Presupuesto B (£)", 100000, max(20000000, 3 * B_def), B_def, max(50000, B_def // 200))
        g = c[1].slider("Crecimiento demanda g %", 0, 40, 15) / 100
        s = c[2].slider("Surtido mínimo s %", 0, 100, 60) / 100
        W_def = int(round(peso_actual * 1.10, -3))
        W = c[3].number_input("Capacidad W (kg)", 1000, max(1000000, 3 * W_def), W_def, max(1000, W_def // 200))
        alfa = c[4].slider("Máx. % del presupuesto por departamento", 20, 100, 45) / 100

        n = len(cat)
        deps = cat.department.unique()
        A_ub = [cat.costo_u.values, cat.peso.values]
        b_ub = [B, W]
        for d in deps:
            A_ub.append(np.where(cat.department == d, cat.costo_u, 0))
            b_ub.append(alfa * B)
        bounds = list(zip(s * cat.unidades, (1 + g) * cat.unidades))
        res = linprog(-cat.margen_u.values, A_ub=np.array(A_ub), b_ub=b_ub, bounds=bounds, method="highs")

        if res.status != 0:
            st.error(f"El problema no tiene solución factible con estos parámetros ({res.message}). "
                     "Aumenta el presupuesto o la capacidad, o reduce el surtido mínimo.")
        else:
            cat["x_opt"] = res.x
            cat["inversion_opt"] = cat.x_opt * cat.costo_u
            cat["margen_opt"] = cat.x_opt * cat.margen_u
            # Comparación: mix actual escalado proporcionalmente al mismo presupuesto
            esc = min(B / presup_actual, 1 + g)
            margen_prop = (cat.unidades * esc * cat.margen_u).sum()
            c = st.columns(4)
            c[0].metric("Margen bruto óptimo", gbp(-res.fun))
            c[1].metric("Margen con el mix actual (proporcional)", gbp(margen_prop))
            c[2].metric("Mejora por optimizar", gbp(-res.fun - margen_prop), f"{var_pct(-res.fun, margen_prop):+.1f}%")
            ventas_opt = (cat.x_opt * cat.precio_u).sum()
            c[3].metric("Margen % del mix óptimo", pct(100 * -res.fun / ventas_opt))
            vista = cat.assign(cambio_pct=100 * (cat.x_opt / cat.unidades - 1))
            fig = px.bar(vista.sort_values("cambio_pct"), x="cambio_pct", y="category_name", color="department",
                         orientation="h", title=f"Cambio de unidades del mix óptimo vs. {ANIO_REF} (%)", height=520)
            st.plotly_chart(fig, width="stretch")
            st.dataframe(vista[["department", "category_name", "precio_u", "costo_u", "margen_u", "unidades", "x_opt",
                                "cambio_pct", "inversion_opt", "margen_opt"]]
                         .style.format({"precio_u": "£{:,.2f}", "costo_u": "£{:,.2f}", "margen_u": "£{:,.2f}",
                                        "unidades": "{:,.0f}", "x_opt": "{:,.0f}", "cambio_pct": "{:+.1f}%",
                                        "inversion_opt": "£{:,.0f}", "margen_opt": "£{:,.0f}"}),
                         width="stretch", hide_index=True)
            st.subheader("Precios sombra (análisis de sensibilidad)")
            etiquetas = ["Presupuesto (£ extra)", "Capacidad (kg extra)"] + [f"Tope {d}" for d in deps]
            sombra = pd.DataFrame({"Restricción": etiquetas, "Holgura": res.ineqlin.residual,
                                   "Precio sombra": -res.ineqlin.marginals})
            st.dataframe(sombra.style.format({"Holgura": "{:,.1f}", "Precio sombra": "{:.4f}"}),
                         width="stretch", hide_index=True)
            ps = -res.ineqlin.marginals[0]
            st.caption(f"Cada £1 adicional de presupuesto de compras genera **£{ps:.3f}** de margen extra. "
                       "Una restricción con holgura > 0 no está limitando la solución.")

    with tabs[1]:
        st.subheader("Selección de la cartera de iniciativas (programación entera binaria)")
        alt = evaluar_alternativas(params())
        st.markdown(r"""
**Variables:** $y_i \in \{0,1\}$ (1 = se ejecuta la iniciativa $i$ de la Fase 4).

$\max \sum_i VAN_i\,y_i \quad$ sujeto a $\quad \sum_i I_i\,y_i \le P$ (presupuesto de inversión),
$\sum_i n_i\,y_i \le K$ (capacidad de gestión; $n_{A+B}=2$, el resto $n_i=1$) y
$y_A + y_B + y_{A+B} \le 1$ (A, B y A+B son excluyentes: A+B ya contiene el efecto conjunto de ambas).
""")
        c = st.columns(2)
        P = c[0].number_input("Presupuesto de inversión P (£)", 0, 1000000, 80000, 5000)
        K = c[1].slider("Máximo de iniciativas simultáneas K", 1, len(alt), 3)
        # Filas de restricción: inversión ≤ P; Σ n_i·y_i ≤ K (A+B pesa 2); y_A + y_B + y_A+B ≤ 1
        excluyentes = alt.codigo.isin(["A", "B", "A+B"]).astype(float).values
        A = np.vstack([alt.inversion.values, alt.n_iniciativas.values, excluyentes])
        r = milp(c=-alt.VAN.values, constraints=LinearConstraint(A, -np.inf, [P, K, 1]),
                 integrality=np.ones(len(alt)), bounds=Bounds(0, 1))
        if r.status != 0:
            st.error("No se encontró solución.")
            # Sin solución: se borra la cartera anterior para que 5.3 y la Fase 6 no muestren una decisión vieja
            st.session_state.pop("cartera", None)
            st.session_state.pop("cartera_ctx", None)
        else:
            alt["seleccionada"] = np.round(r.x).astype(bool)
            st.session_state["cartera"] = alt
            # Contexto con el que se calculó (lo usa la Fase 6 para mostrar alcance y detectar si quedó desactualizada)
            st.session_state["cartera_ctx"] = dict(params=dict(params()), P=P, K=K, anio=ANIO_REF)
            c = st.columns(3)
            c[0].metric("VAN total de la cartera", gbp(-r.fun))
            c[1].metric("Inversión utilizada", gbp(alt.loc[alt.seleccionada, "inversion"].sum()), f"de {gbp(P)}",
                        delta_color="off")
            c[2].metric("Impacto anual en margen", gbp(alt.loc[alt.seleccionada, "impacto_anual"].sum()))
            st.dataframe(alt[["alternativa", "inversion", "impacto_anual", "VAN", "n_iniciativas", "seleccionada"]]
                         .style.format({"inversion": "£{:,.0f}", "impacto_anual": "£{:,.0f}", "VAN": "£{:,.0f}"})
                         .apply(lambda f: ["background-color: #d8f0e0" if f.seleccionada else "" for _ in f], axis=1),
                         width="stretch", hide_index=True)
            st.caption("Los parámetros de cada iniciativa se editan en la Fase 4 → 4.3 Evaluación de alternativas.")

    with tabs[2]:
        st.subheader("Selección de la mejor alternativa")
        cartera = st.session_state.get("cartera")
        if cartera is None:
            st.info("Abre primero la pestaña 5.2 para calcular la cartera óptima.")
        else:
            sel = cartera[cartera.seleccionada]
            base_mb = kpis(d_ref)["margen"]
            base_v = kpis(d_ref)["ventas"]
            st.success("**Decisión recomendada:** ejecutar " + ", ".join(f"**{a}**" for a in sel.alternativa) +
                       f". Esta combinación aporta un VAN de **{gbp(sel.VAN.sum())}** y suma unos "
                       f"**{gbp(sel.impacto_anual.sum())}/año** de margen bruto "
                       f"(≈ **{100 * sel.impacto_anual.sum() / base_v:+.2f} p.p.** sobre las ventas de {ANIO_REF}).")
            descartadas = cartera[~cartera.seleccionada]
            if len(descartadas):
                st.markdown("**Descartadas:** " + "; ".join(
                    f"{a} (VAN {gbp(v)})" for a, v in zip(descartadas.alternativa, descartadas.VAN)))
            st.markdown("""
La decisión se complementa con el **mix óptimo de compras (5.1)**: redirigir el presupuesto hacia las
categorías de mayor margen unitario, respetando el surtido mínimo, la capacidad y los topes por departamento.
""")
            fig = go.Figure(go.Waterfall(
                x=[f"MB {ANIO_REF}"] + list(sel.alternativa) + ["MB con iniciativas"],
                measure=["absolute"] + ["relative"] * len(sel) + ["total"],
                y=[base_mb] + list(sel.impacto_anual) + [0]))
            fig.update_layout(title="Puente de margen bruto anual (£)", height=420)
            st.plotly_chart(fig, width="stretch")


def graficos_dashboard(actual: pd.DataFrame, anterior: pd.DataFrame, meta_margen: float | None = None):
    """Gráficos principales de la Fase 6. `actual` y `anterior` deben tener los mismos filtros, salvo el año."""
    if actual.empty:
        st.warning("No hay datos para los filtros elegidos.")
        return
    meta_margen = meta_margen_pct() if meta_margen is None else meta_margen

    def mostrar(columna, figura):
        columna.plotly_chart(figura, width="stretch")

    def agrupar(df, campo):
        # Suma ventas y margen, y calcula el % sobre esos totales (no promedia porcentajes)
        g = df.groupby(campo, as_index=False, observed=True)[["sales_amount", "gross_margin"]].sum()
        g["margen_pct"] = 100 * g.gross_margin / g.sales_amount.where(g.sales_amount != 0)  # evita dividir por 0
        return g

    # 1 y 2. Evolución mensual: año elegido frente al anterior (sustituyen a los antiguos
    # "Ventas mensuales vs. año anterior" y "Evolución del margen bruto %")
    c1, c2 = st.columns(2)
    datos = pd.concat([anterior, actual])
    mensual = agrupar(datos.assign(anio=datos.fecha.dt.year.astype(str), mes=datos.fecha.dt.month),
                      ["anio", "mes", "nombre_mes"]).sort_values(["anio", "mes"])
    orden = {"nombre_mes": mensual.drop_duplicates("mes").sort_values("mes").nombre_mes.tolist(),
             "anio": sorted(mensual.anio.unique())}
    mostrar(c1, px.line(mensual, x="nombre_mes", y="sales_amount", color="anio", markers=True,
                        category_orders=orden, title="Ventas mensuales (£)",
                        labels={"nombre_mes": "Mes", "sales_amount": "Ventas (£)", "anio": "Año"}))
    fig = px.line(mensual, x="nombre_mes", y="margen_pct", color="anio", markers=True, category_orders=orden,
                  title="Margen bruto (%)", labels={"nombre_mes": "Mes", "margen_pct": "Margen %", "anio": "Año"})
    fig.add_hline(y=meta_margen, line_dash="dash", annotation_text=f"Meta {meta_margen}%")
    mostrar(c2, fig)
    if anterior.empty:
        st.caption("Sin datos del año anterior con estos filtros: los gráficos mensuales muestran solo el año elegido.")

    # 3 y 4. Departamentos y tiendas (sustituyen al anillo "Mix de ventas por departamento"
    # y al "Ranking de tiendas")
    c3, c4 = st.columns(2)
    mostrar(c3, px.bar(agrupar(actual, "department").sort_values("sales_amount", ascending=False),
                       x="department", y="sales_amount", color="margen_pct", color_continuous_scale="RdYlGn",
                       title="Ventas y margen % por departamento",
                       labels={"department": "Departamento", "sales_amount": "Ventas (£)", "margen_pct": "Margen %"}))
    tiendas = agrupar(actual, "store_name").sort_values("gross_margin")
    mostrar(c4, px.bar(tiendas, x="gross_margin", y="store_name", orientation="h", color="margen_pct",
                       color_continuous_scale="RdYlGn", title="Margen bruto por tienda (£)", height=430,
                       labels={"store_name": "Tienda", "gross_margin": "Margen bruto (£)", "margen_pct": "Margen %"}))

    # 5. Clientes (gráfico nuevo: no existía en la Fase 6)
    mostrar(st, px.bar(agrupar(actual, "loyalty_tier_name"), x="loyalty_tier_name", y="sales_amount",
                       category_orders={"loyalty_tier_name": ["Bronze", "Silver", "Gold", "Platinum"]},
                       title="Ventas por nivel de fidelidad (£)",
                       labels={"loyalty_tier_name": "Nivel", "sales_amount": "Ventas (£)"}))


def resumen_decision_fase5():
    """Resume la cartera óptima ya calculada en Fase 5 → 5.2. No recalcula nada ni usa cifras fijas."""
    st.subheader("Decisión de la Fase 5 (cartera óptima de iniciativas)")
    cartera, ctx = st.session_state.get("cartera"), st.session_state.get("cartera_ctx")
    if cartera is None or ctx is None:
        st.warning("La decisión de la Fase 5 no está disponible en esta sesión: abre la Fase 5 para calcular la "
                   "cartera óptima y vuelve a esta página.")
        return
    if ctx["params"] != params() or ctx["anio"] != ANIO_REF:
        st.warning("Los supuestos de la Fase 4 cambiaron después de calcular la cartera: abre de nuevo la Fase 5 "
                   "para actualizar la decisión.")
        return
    sel = cartera[cartera.seleccionada]
    if sel.empty:
        st.info(f"Con P = {gbp(ctx['P'])} y K = {ctx['K']}, la cartera óptima no selecciona ninguna iniciativa.")
    else:
        st.success("**Decisión:** ejecutar " + ", ".join(f"**{a}**" for a in sel.alternativa) +
                   f". VAN {gbp(sel.VAN.sum())}, inversión {gbp(sel.inversion.sum())}, "
                   f"impacto en margen {gbp(sel.impacto_anual.sum())}/año.")
    p = ctx["params"]
    st.caption(
        f"*Alcance (global):* año base {ctx['anio']}, toda la empresa; **no** aplica los filtros de este dashboard. "
        f"*Supuestos:* presupuesto de inversión P = {gbp(ctx['P'])}, máximo K = {ctx['K']} iniciativas (A+B cuenta "
        f"como 2; A, B y A+B son excluyentes), tasa {p['tasa']}% y horizonte {p['horizonte']} años para el VAN; "
        "por iniciativa: " + "; ".join(f"{c}: {s}" for c, s in zip(sel.codigo, sel.supuesto)) +
        ". Los supuestos se editan en la Fase 4 → 4.3." if len(sel) else
        f"*Alcance (global):* año base {ctx['anio']}, sin filtros del dashboard. *Supuestos:* P = {gbp(ctx['P'])}, "
        f"K = {ctx['K']}, tasa {p['tasa']}%, horizonte {p['horizonte']} años (Fase 4 → 4.3).")


def pagina_fase6():
    df = cargar_modelo()
    st.title("Fase 6 · Dashboard de Business Intelligence")
    st.caption("Integración de datos, análisis y modelos · Todas las materias")

    with st.sidebar:
        st.markdown("### Filtros del dashboard")
        anio = st.selectbox("Año", sorted(df["año"].unique(), reverse=True))
        regiones = st.multiselect("Región", sorted(df.region.unique()))
        tipos = st.multiselect("Tipo de tienda", sorted(df.store_type.unique()))
        deps = st.multiselect("Departamento", sorted(df.department.unique()))
        tiers = st.multiselect("Nivel de lealtad", ["Bronze", "Silver", "Gold", "Platinum"])

    f = df
    for col, val in [("region", regiones), ("store_type", tipos), ("department", deps), ("loyalty_tier_name", tiers)]:
        if val:
            f = f[f[col].isin(val)]
    act, ant = f[f["año"] == anio], f[f["año"] == anio - 1]
    if act.empty:
        st.warning("No hay datos con los filtros seleccionados.")
        return

    aviso_ant = aviso_comparacion(f, anio, anio - 1)
    tarjetas_kpi(act, ant if len(ant) else None)
    if aviso_ant:
        st.warning(aviso_ant)
    else:
        st.caption(f"Variaciones respecto a {anio - 1}.")

    # Gráficos 1–5: `act` y `ant` salen del mismo `f` (mismos filtros); solo cambia el año
    graficos_dashboard(act, ant, meta_margen=meta_margen_pct())

    # Gráficos que la función no cubre (se conservan)
    c1, c2 = st.columns(2)
    top = resumen_por(act, ["product_name", "department"]).nlargest(10, "margen")
    fig = px.bar(top.sort_values("margen"), x="margen", y="product_name", color="department", orientation="h",
                 title="Top 10 productos por margen (£)")
    c1.plotly_chart(fig, width="stretch")
    canal = resumen_por(f, ["año", "canal"])
    fig = px.bar(canal, x="año", y="part_ventas_pct", color="canal", text_auto=".1f", title="Participación por canal (%)")
    fig.update_xaxes(dtick=1)
    c2.plotly_chart(fig, width="stretch")

    st.header("Conclusiones y recomendaciones")
    # Todo se calcula con `act` (año elegido + filtros) y `ant` (año anterior, mismos filtros).
    # Lo que no depende de los filtros se marca como *(global)*.
    activos = [f"{n}: {', '.join(map(str, v))}" for n, v in
               [("región", regiones), ("tipo de tienda", tipos), ("departamento", deps), ("nivel", tiers)] if v]
    st.caption(f"Calculadas para el año **{anio}** y " +
               (f"los filtros **{'; '.join(activos)}**." if activos else "**sin filtros**.") +
               " Las marcadas como *(global)* no dependen de los filtros.")
    concl, recom = [], []

    # 1) Variación interanual (y acumulado aparte), solo si el año anterior es comparable
    if aviso_ant:
        concl.append(f"Variación interanual no calculada: {aviso_ant}")
    else:
        ka, kp = kpis(act), kpis(ant)
        dv, dm = var_pct(ka["ventas"], kp["ventas"]), ka["margen_pct"] - kp["margen_pct"]
        lectura = ("el crecimiento no es rentable" if dv > 0 and dm < 0 else
                   "las ventas crecen sin perder margen" if dv > 0 else "las ventas no crecen")
        concl.append(f"Frente a {anio - 1}, las ventas variaron **{dv:+.1f}%** y el margen bruto % "
                     f"**{dm:+.1f} p.p.**: {lectura}.")
    anio_ini = int(f["año"].min())
    if anio_ini < anio - 1 and aviso_comparacion(f, anio, anio_ini) is None:
        ki, ka = kpis(f[f["año"] == anio_ini]), kpis(act)
        concl.append(f"*Acumulado {anio_ini}–{anio}:* ventas {var_pct(ka['ventas'], ki['ventas']):+.1f}%, "
                     f"margen bruto % {ka['margen_pct'] - ki['margen_pct']:+.1f} p.p.")

    # 2) Departamentos: el de más peso se elige por participación; el de menor/mayor margen, por margen %
    dep_sel = resumen_por(act, "department")
    peso = dep_sel.loc[dep_sel.part_ventas_pct.idxmax()]
    bajo = dep_sel.loc[dep_sel.margen_pct.idxmin()]
    alto = dep_sel.loc[dep_sel.margen_pct.idxmax()]
    if len(dep_sel) == 1:
        concl.append(f"La selección tiene un solo departamento: **{peso.department}** (margen {peso.margen_pct:.1f}%).")
    elif peso.department == bajo.department:
        concl.append(f"**{peso.department}** es el departamento con más peso en las ventas ({peso.part_ventas_pct:.0f}%) "
                     f"y también el de menor margen ({bajo.margen_pct:.1f}%). **{alto.department}** tiene el margen "
                     f"más alto ({alto.margen_pct:.1f}%).")
    else:
        concl.append(f"**{peso.department}** es el departamento con más peso en las ventas ({peso.part_ventas_pct:.0f}%). "
                     f"El de menor margen es **{bajo.department}** ({bajo.margen_pct:.1f}%) y el de mayor margen, "
                     f"**{alto.department}** ({alto.margen_pct:.1f}%).")

    # 3) Costos vs. precios (interanual) y concentración de proveedores
    pv = act.groupby(["company_name", "pais_proveedor"]).cost_amount.sum().sort_values(ascending=False)  # hay nombres repetidos
    n80 = int((100 * pv.cumsum() / pv.sum() < 80).sum() + 1)
    if aviso_ant:
        concl.append(f"{n80} de {len(pv)} proveedores concentran el 80% del costo.")
    else:
        dc = var_pct(act.cost_amount.sum() / act.quantity.sum(), ant.cost_amount.sum() / ant.quantity.sum())
        dpr = var_pct(act.sales_amount.sum() / act.quantity.sum(), ant.sales_amount.sum() / ant.quantity.sum())
        concl.append(f"Frente a {anio - 1}, el costo unitario medio varió {dc:+.1f}% y el precio unitario medio "
                     f"{dpr:+.1f}%" + (": **los costos crecen más rápido que los precios**" if dc > dpr else "") +
                     f" (promedios ponderados; incluyen el efecto mezcla). {n80} de {len(pv)} proveedores "
                     "concentran el 80% del costo.")

    # 4) Tiendas: año elegido y filtros de región/tipo; la contribución es de la tienda completa
    rt = rentabilidad_tiendas(**{k: params()[k] for k in ("renta_ft2", "costo_ft", "costo_pt", "costo_online")},
                              anio=anio)
    rt = rt[rt.store_name.isin(act.store_name.unique())]
    neg = rt[rt.contribucion < 0].store_name.tolist()
    nota_t = (" *(por tienda completa: no aplica los filtros de departamento ni de nivel; costos supuestos de la "
              "Fase 4)*")
    concl.append(("Tiendas con contribución negativa en " + str(anio) + ": **" + ", ".join(neg) + "**." if neg else
                  f"Ninguna tienda de la selección tiene contribución negativa en {anio}.") + nota_t)

    # 5) Importe por ticket entre niveles de lealtad (ANOVA sobre la selección)
    tk = act.groupby("sale_id").agg(importe=("sales_amount", "sum"), tier=("loyalty_tier_name", "first"))
    grupos = [g.importe.values for _, g in tk.groupby("tier") if len(g) > 1]
    medias_t = tk.groupby("tier").importe.mean()
    p_lealtad = stats.f_oneway(*grupos).pvalue if len(grupos) >= 2 else None
    if p_lealtad is None:
        concl.append("No se pueden comparar niveles de lealtad con la selección actual (hay un solo nivel).")
    elif p_lealtad < 0.05:
        concl.append(f"El importe medio por ticket difiere entre niveles de lealtad (ANOVA, p = {p_lealtad:.1e}): "
                     f"va de £{medias_t.min():,.2f} ({medias_t.idxmin()}) a £{medias_t.max():,.2f} ({medias_t.idxmax()}).")
    else:
        concl.append(f"No hay diferencias significativas de importe por ticket entre niveles (ANOVA, p = {p_lealtad:.2f}).")

    # Recomendaciones
    dep_costo = resumen_por(act, "department").sort_values("costo", ascending=False).iloc[0].department
    recom.append(f"**Renegociar los costos** con los {n80} proveedores que concentran el 80% del costo, empezando por "
                 f"**{dep_costo}** (el departamento con más costo en la selección).")
    if len(dep_sel) > 1:
        recom.append(f"**Revisar precios y mix** en **{bajo.department}**, el departamento de menor margen de la "
                     f"selección ({bajo.margen_pct:.1f}%), por ejemplo vendiendo accesorios de mayor margen.")
    top_m = dep_sel.sort_values("margen_pct", ascending=False).department.head(3).tolist()
    recom.append("**Reasignar el presupuesto de compras** según el mix óptimo de la Fase 5 *(global: año "
                 f"{ANIO_REF}, sin filtros)*. En la selección, los departamentos de mayor margen son: "
                 f"{', '.join(top_m)}.")
    if p_lealtad is not None and p_lealtad < 0.05 and {"Silver", "Gold"} <= set(medias_t.index) \
            and medias_t["Gold"] > medias_t["Silver"]:
        recom.append(f"**Escalar el programa de lealtad (Silver → Gold):** en la selección, el ticket medio Gold es "
                     f"£{medias_t['Gold']:,.2f} frente a £{medias_t['Silver']:,.2f} de Silver.")
    else:
        recom.append("**Programa de lealtad:** la selección no muestra que Gold gaste más que Silver; validar antes "
                     "de invertir en el ascenso de nivel.")
    recom.append("**Reactivar** a los clientes del segmento \"En riesgo\" *(global: la segmentación RFM usa todo "
                 "el histórico)*.")
    recom.append(("**Revisar la red de tiendas:** evaluar el cierre o reformato de " + ", ".join(neg) +
                  " y reforzar el canal online y el *click & collect*." if neg else
                  "**Red de tiendas:** sin tiendas con contribución negativa en la selección; mantener el seguimiento.")
                 + nota_t)
    recom.append("**Gobierno del dato** *(global)*: cargar el DW de forma incremental cada mes, monitorear los KPIs "
                 "en este dashboard y añadir al DW los gastos operativos por tienda (hoy no existen).")

    st.markdown("**Conclusiones**\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(concl, 1)) +
                "\n\n**Recomendaciones para la toma de decisiones**\n" +
                "\n".join(f"{i}. {t}" for i, t in enumerate(recom, 1)))
    resumen_decision_fase5()
    st.download_button("⬇️ Descargar datos filtrados (CSV)", act.to_csv(index=False).encode("utf-8-sig"),
                       f"ventas_filtradas_{anio}.csv", "text/csv")


# =========================================================================== #
# Menú principal
# =========================================================================== #
PAGINAS = {
    "🏠 Inicio · Presentación del caso": pagina_inicio,
    "1️⃣ Fase 1 · Problema y KPIs": pagina_fase1,
    "2️⃣ Fase 2 · Data Warehouse": pagina_fase2,
    "3️⃣ Fase 3 · Estadística y modelización": pagina_fase3,
    "4️⃣ Fase 4 · Finanzas y marketing": pagina_fase4,
    "5️⃣ Fase 5 · Optimización": pagina_fase5,
    "6️⃣ Fase 6 · Dashboard BI": pagina_fase6,
}


def main():
    if not DB_PATH.exists():
        st.error("No se encontró la base de datos. Ejecuta primero: `python etl_archive.py`")
        st.stop()
    global ANIO_REF
    ANIO_REF = anio_referencia()
    if ANIO_REF is None:
        st.error("No hay ningún año con los 12 meses de datos: no se puede fijar el año de referencia.")
        st.stop()
    with st.sidebar:
        st.title("Elite Retail UK")
        st.caption("Proyecto Integrador · BI")
        eleccion = st.radio("Menú", list(PAGINAS), label_visibility="collapsed")
        st.divider()
    PAGINAS[eleccion]()


main()
