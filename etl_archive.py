"""
ETL de los datos REALES del TPS (carpeta archive/) hacia el Data Warehouse
DW_Elite_Retail_Destino (mismo esquema estrella de DW_Elite_Retail_Destino.sql.txt).

Genera:
  - data/elite_retail_dw.db  (SQLite, lo lee el dashboard app.py)
  - data/csv/*.csv           (un CSV por tabla, para cargar en SQL Server/SSIS)

Fuentes (archive/):
  customers_master.csv, products_catalog.csv, product_categories.csv,
  supplier_directory.csv, store_locations.csv, staff_records.csv,
  sales_raw_oltp.csv

Reglas de transformación:
  - Cada transacción del OLTP es una línea: sale_id = sale_detail_id = txn_id.
  - unit_price = retail_price y unit_cost = unit_cost del catálogo de productos
    (el OLTP no trae precio en la transacción).
  - El proveedor de la venta es el proveedor del producto.
  - tiempo_key = AAAAMM de event_time.
  - Se descartan filas con claves huérfanas, cantidad <= 0, fecha inválida o txn_id duplicado.

Uso:  python etl_archive.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
SRC = BASE / "archive"
DATA_DIR = BASE / "data"
CSV_DIR = DATA_DIR / "csv"
DB_PATH = DATA_DIR / "elite_retail_dw.db"

MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


def leer(nombre: str, **kw) -> pd.DataFrame:
    return pd.read_csv(SRC / f"{nombre}.csv", **kw)


def con_surrogate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df.insert(0, key, range(1, len(df) + 1))
    return df


def main():
    DATA_DIR.mkdir(exist_ok=True)
    CSV_DIR.mkdir(exist_ok=True)
    calidad: list[tuple[str, int]] = []

    # ---------------- Extracción ----------------
    print("Leyendo archive/ ...")
    clientes = leer("customers_master")
    productos = leer("products_catalog")
    categorias = leer("product_categories")
    proveedores = leer("supplier_directory")
    tiendas = leer("store_locations")
    staff = leer("staff_records")
    ventas = leer("sales_raw_oltp")
    calidad.append(("Transacciones leídas", len(ventas)))

    # ---------------- Dimensiones ----------------
    cli = clientes.drop_duplicates("customer_id").copy()
    cli["full_name"] = (cli.first_name.fillna("") + " " + cli.last_name.fillna("")).str.strip()
    cli = cli.rename(columns={"loyalty_tier": "loyalty_tier_name"})
    cli = con_surrogate(cli[["customer_id", "full_name", "email", "phone", "date_of_birth", "gender",
                             "street_address", "city", "postcode", "country", "loyalty_tier_name",
                             "registration_date"]], "cliente_key")

    prod = (productos.drop_duplicates("product_id")
            .merge(categorias.rename(columns={"manager_name": "category_manager"}), on="category_id", how="left"))
    prod_precio = prod[["product_id", "supplier_id", "retail_price", "unit_cost"]]
    prod = con_surrogate(prod[["product_id", "product_name", "sku_code", "brand", "color", "material",
                               "weight_kg", "reorder_level", "is_active", "category_name", "department",
                               "category_manager"]], "producto_key")
    prod["is_active"] = prod.is_active.astype(int)

    prov = con_surrogate(proveedores.drop_duplicates("supplier_id")[
        ["supplier_id", "company_name", "contact_person", "contact_email", "phone_number", "address",
         "city", "country", "credit_limit", "payment_terms"]], "proveedor_key")
    prov["credit_limit"] = prov.credit_limit.astype(float)

    # manager_id de store_locations (101-120) no existe en staff_records (201-700):
    # se busca primero en staff y, si no aparece, se deja el identificador como texto.
    nombres_staff = staff.set_index("staff_id").staff_name
    tie = tiendas.drop_duplicates("store_id").copy()
    tie["manager_name"] = tie.manager_id.map(nombres_staff).fillna("Manager ID " + tie.manager_id.astype(str))
    tie["square_footage"] = tie.square_footage.astype(float)
    tie = con_surrogate(tie[["store_id", "store_name", "store_type", "region", "manager_name",
                             "opening_year", "square_footage"]], "tienda_key")

    emp = staff.drop_duplicates("staff_id").copy()
    emp["is_full_time"] = emp.is_full_time.astype(str).str.lower().isin(["true", "1"]).astype(int)
    emp = con_surrogate(emp[["staff_id", "staff_name", "job_title", "hire_date", "is_full_time"]], "empleado_key")

    metodos = sorted(ventas.payment_method.dropna().str.strip().unique())
    pag = con_surrogate(pd.DataFrame({"payment_method_id": range(1, len(metodos) + 1),
                                      "payment_method_name": metodos}), "metodo_pago_key")

    # ---------------- Limpieza de hechos ----------------
    v = ventas.copy()
    v["payment_method"] = v.payment_method.str.strip()
    v["ts"] = pd.to_datetime(v.event_time, errors="coerce", format="mixed")

    def descartar(mask: pd.Series, motivo: str):
        nonlocal v
        calidad.append((motivo, int(mask.sum())))
        v = v[~mask]

    descartar(v.txn_id.duplicated(), "Descartadas: txn_id duplicado")
    descartar(v.ts.isna(), "Descartadas: fecha inválida")
    descartar(v.quantity.isna() | (v.quantity <= 0), "Descartadas: cantidad <= 0 o nula")
    for col, dim in [("customer_id", cli), ("product_id", prod), ("store_id", tie), ("staff_id", emp)]:
        descartar(~v[col].isin(dim[col]), f"Descartadas: {col} huérfano")
    descartar(v.payment_method.isna(), "Descartadas: método de pago nulo")

    # Aviso (no se descarta): el empleado figura asignado a otra tienda en staff_records
    st_tienda = staff.set_index("staff_id").store_id
    calidad.append(("Aviso: empleado asignado a otra tienda (se conserva)",
                    int((v.staff_id.map(st_tienda) != v.store_id).sum())))

    # ---------------- dim_tiempo ----------------
    v["tiempo_key"] = v.ts.dt.year * 100 + v.ts.dt.month
    anios = sorted(v.ts.dt.year.unique())
    t = pd.DataFrame([{"tiempo_key": a * 100 + m, "mes": m, "nombre_mes": MESES[m - 1],
                       "semestre": 1 if m <= 6 else 2, "año": a} for a in anios for m in range(1, 13)])

    # ---------------- fact_ventas (lookup de claves subrogadas) ----------------
    print("Construyendo fact_ventas ...")
    f = (v.merge(prod_precio, on="product_id")
          .merge(cli[["customer_id", "cliente_key"]], on="customer_id")
          .merge(prod[["product_id", "producto_key"]], on="product_id")
          .merge(prov[["supplier_id", "proveedor_key"]], on="supplier_id")
          .merge(tie[["store_id", "tienda_key"]], on="store_id")
          .merge(emp[["staff_id", "empleado_key"]], on="staff_id")
          .merge(pag[["payment_method_name", "metodo_pago_key"]],
                 left_on="payment_method", right_on="payment_method_name"))
    f = f.rename(columns={"retail_price": "unit_price"}).sort_values("txn_id").reset_index(drop=True)
    f["sale_id"] = f.txn_id
    f["sale_detail_id"] = f.txn_id
    f = f[["sale_id", "sale_detail_id", "tiempo_key", "cliente_key", "producto_key", "proveedor_key",
           "tienda_key", "empleado_key", "metodo_pago_key", "quantity", "unit_price", "unit_cost"]]
    f.insert(0, "venta_key", range(1, len(f) + 1))
    f["sales_amount"] = (f.quantity * f.unit_price).round(4)
    f["cost_amount"] = (f.quantity * f.unit_cost).round(4)
    f["gross_margin"] = (f.quantity * (f.unit_price - f.unit_cost)).round(4)
    f["line_count"] = 1
    calidad.append(("Filas cargadas en fact_ventas", len(f)))

    # ---------------- Carga ----------------
    tablas = {"dim_tiempo": t, "dim_cliente": cli, "dim_producto": prod, "dim_proveedor": prov,
              "dim_tienda": tie, "dim_empleado": emp, "dim_metodo_pago": pag, "fact_ventas": f}
    if DB_PATH.exists():
        DB_PATH.unlink()
    print("Escribiendo SQLite y CSV ...")
    with sqlite3.connect(DB_PATH) as con:
        for nombre, df in tablas.items():
            df.to_sql(nombre, con, index=False, chunksize=50_000)
            df.to_csv(CSV_DIR / f"{nombre}.csv", index=False, encoding="utf-8-sig")
        con.execute("CREATE INDEX IX_fact_ventas_tiempo ON fact_ventas(tiempo_key)")
        con.execute("CREATE INDEX IX_fact_ventas_producto ON fact_ventas(producto_key)")
        con.execute("CREATE INDEX IX_fact_ventas_tienda ON fact_ventas(tienda_key)")
        pd.DataFrame(calidad, columns=["regla", "filas"]).to_sql("etl_calidad", con, index=False)

    print(f"\nBase creada en: {DB_PATH}")
    for nombre, df in tablas.items():
        print(f"  {nombre:<18} {len(df):>9,} filas")
    print("\nControl de calidad:")
    for regla, n in calidad:
        print(f"  {regla:<55} {n:>9,}")


if __name__ == "__main__":
    main()
