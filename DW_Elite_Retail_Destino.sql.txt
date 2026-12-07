/* ELITE RETAIL UK - DATA WAREHOUSE DESTINO
   SQL Server / SSIS. Ejecutar en SSMS.
   No modifica la base existente dw_elite_retail_uk.
   Dimensiones tipo 1 (sin historización SCD2); hechos incrementales.
   Verificar nombres/tipos de claves naturales contra el TPS antes del ETL.
*/
USE master;
GO
IF DB_ID(N'DW_Elite_Retail_Destino') IS NULL
    CREATE DATABASE DW_Elite_Retail_Destino;
GO
USE DW_Elite_Retail_Destino;
GO

IF OBJECT_ID(N'dbo.dim_tiempo', N'U') IS NULL
CREATE TABLE dbo.dim_tiempo (
    tiempo_key INT NOT NULL PRIMARY KEY, -- AAAAMM
    mes TINYINT NOT NULL CHECK (mes BETWEEN 1 AND 12),
    nombre_mes NVARCHAR(20) NOT NULL,
    semestre TINYINT NOT NULL CHECK (semestre IN (1,2)),
    [año] SMALLINT NOT NULL,
    CONSTRAINT CK_dim_tiempo_key CHECK (tiempo_key = [año] * 100 + mes)
);
GO
IF OBJECT_ID(N'dbo.dim_cliente', N'U') IS NULL
CREATE TABLE dbo.dim_cliente (
    cliente_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    customer_id INT NOT NULL, -- clave natural del TPS
    full_name NVARCHAR(220) NULL,
    email NVARCHAR(255) NULL,
    phone NVARCHAR(50) NULL,
    date_of_birth DATE NULL,
    gender NVARCHAR(30) NULL,
    street_address NVARCHAR(300) NULL,
    city NVARCHAR(120) NULL,
    postcode NVARCHAR(30) NULL,
    country NVARCHAR(120) NULL,
    loyalty_tier_name NVARCHAR(80) NULL,
    registration_date DATE NULL,
    CONSTRAINT UQ_dim_cliente_customer UNIQUE (customer_id)
);
GO
IF OBJECT_ID(N'dbo.dim_producto', N'U') IS NULL
CREATE TABLE dbo.dim_producto (
    producto_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    product_id INT NOT NULL,
    product_name NVARCHAR(250) NULL,
    sku_code NVARCHAR(100) NULL,
    brand NVARCHAR(120) NULL,
    color NVARCHAR(80) NULL,
    material NVARCHAR(120) NULL,
    weight_kg DECIMAL(18,4) NULL,
    reorder_level INT NULL,
    is_active BIT NULL,
    category_name NVARCHAR(150) NULL,
    department NVARCHAR(150) NULL,
    category_manager NVARCHAR(200) NULL,
    CONSTRAINT UQ_dim_producto_product UNIQUE (product_id)
);
GO
IF OBJECT_ID(N'dbo.dim_proveedor', N'U') IS NULL
CREATE TABLE dbo.dim_proveedor (
    proveedor_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    supplier_id INT NOT NULL,
    company_name NVARCHAR(250) NULL,
    contact_person NVARCHAR(200) NULL,
    contact_email NVARCHAR(255) NULL,
    phone_number NVARCHAR(50) NULL,
    address NVARCHAR(300) NULL,
    city NVARCHAR(120) NULL,
    country NVARCHAR(120) NULL,
    credit_limit DECIMAL(19,2) NULL,
    payment_terms NVARCHAR(150) NULL,
    CONSTRAINT UQ_dim_proveedor_supplier UNIQUE (supplier_id)
);
GO
IF OBJECT_ID(N'dbo.dim_tienda', N'U') IS NULL
CREATE TABLE dbo.dim_tienda (
    tienda_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    store_id INT NOT NULL,
    store_name NVARCHAR(200) NULL,
    store_type NVARCHAR(100) NULL,
    region NVARCHAR(150) NULL,
    manager_name NVARCHAR(200) NULL,
    opening_year SMALLINT NULL,
    square_footage DECIMAL(18,2) NULL,
    CONSTRAINT UQ_dim_tienda_store UNIQUE (store_id)
);
GO
IF OBJECT_ID(N'dbo.dim_empleado', N'U') IS NULL
CREATE TABLE dbo.dim_empleado (
    empleado_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    staff_id INT NOT NULL,
    staff_name NVARCHAR(200) NULL,
    job_title NVARCHAR(150) NULL,
    hire_date DATE NULL,
    is_full_time BIT NULL,
    CONSTRAINT UQ_dim_empleado_staff UNIQUE (staff_id)
);
GO
IF OBJECT_ID(N'dbo.dim_metodo_pago', N'U') IS NULL
CREATE TABLE dbo.dim_metodo_pago (
    metodo_pago_key INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    payment_method_id INT NOT NULL,
    payment_method_name NVARCHAR(150) NULL,
    CONSTRAINT UQ_dim_metodo_pago_id UNIQUE (payment_method_id)
);
GO
IF OBJECT_ID(N'dbo.fact_ventas', N'U') IS NULL
CREATE TABLE dbo.fact_ventas (
    venta_key BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    sale_id BIGINT NOT NULL,
    sale_detail_id BIGINT NOT NULL, -- identifica la línea para carga incremental
    tiempo_key INT NOT NULL,
    cliente_key INT NOT NULL,
    producto_key INT NOT NULL,
    proveedor_key INT NOT NULL,
    tienda_key INT NOT NULL,
    empleado_key INT NOT NULL,
    metodo_pago_key INT NOT NULL,
    quantity INT NOT NULL,
    unit_price DECIMAL(19,4) NOT NULL,
    unit_cost DECIMAL(19,4) NOT NULL,
    sales_amount AS (CONVERT(DECIMAL(28,4), quantity * unit_price)) PERSISTED,
    cost_amount AS (CONVERT(DECIMAL(28,4), quantity * unit_cost)) PERSISTED,
    gross_margin AS (CONVERT(DECIMAL(28,4), quantity * (unit_price - unit_cost))) PERSISTED,
    line_count AS (CONVERT(INT, 1)) PERSISTED,
    CONSTRAINT UQ_fact_ventas_sale_detail UNIQUE (sale_detail_id),
    CONSTRAINT CK_fact_ventas_quantity CHECK (quantity > 0),
    CONSTRAINT CK_fact_ventas_prices CHECK (unit_price >= 0 AND unit_cost >= 0),
    CONSTRAINT FK_fact_tiempo FOREIGN KEY (tiempo_key) REFERENCES dbo.dim_tiempo(tiempo_key),
    CONSTRAINT FK_fact_cliente FOREIGN KEY (cliente_key) REFERENCES dbo.dim_cliente(cliente_key),
    CONSTRAINT FK_fact_producto FOREIGN KEY (producto_key) REFERENCES dbo.dim_producto(producto_key),
    CONSTRAINT FK_fact_proveedor FOREIGN KEY (proveedor_key) REFERENCES dbo.dim_proveedor(proveedor_key),
    CONSTRAINT FK_fact_tienda FOREIGN KEY (tienda_key) REFERENCES dbo.dim_tienda(tienda_key),
    CONSTRAINT FK_fact_empleado FOREIGN KEY (empleado_key) REFERENCES dbo.dim_empleado(empleado_key),
    CONSTRAINT FK_fact_pago FOREIGN KEY (metodo_pago_key) REFERENCES dbo.dim_metodo_pago(metodo_pago_key)
);
GO
CREATE INDEX IX_fact_ventas_tiempo ON dbo.fact_ventas(tiempo_key);
CREATE INDEX IX_fact_ventas_producto ON dbo.fact_ventas(producto_key);
CREATE INDEX IX_fact_ventas_tienda ON dbo.fact_ventas(tienda_key);
GO
-- Comprobación de creación y conteos (deben empezar en 0)
SELECT t.name AS Tabla, SUM(p.rows) AS Registros
FROM sys.tables t
JOIN sys.partitions p ON t.object_id = p.object_id AND p.index_id IN (0,1)
WHERE t.name LIKE 'dim[_]%' OR t.name = 'fact_ventas'
GROUP BY t.name ORDER BY t.name;
GO
