# Databricks notebook source
# Unity Catalog
dbutils.widgets.text("catalog", "", "Catalog")
dbutils.widgets.text("schema_brz", "", "BRZ Schema")
dbutils.widgets.text("volume_brz", "", "BRZ Volume")

dbutils.widgets.text("schema_slv", "", "SILVER Schema")
dbutils.widgets.text("volume_slv", "", "SILVER Volume")

dbutils.widgets.text("table_name", "", "Table name")


uc_catalog = dbutils.widgets.get("catalog")

schema_brz = dbutils.widgets.get("schema_brz")
volume_brz = dbutils.widgets.get("volume_brz")

schema_slv = dbutils.widgets.get("schema_slv")
volume_slv = dbutils.widgets.get("volume_slv")

table_name = dbutils.widgets.get("table_name")


# COMMAND ----------

print("=== Unity Catalog configuration ===")
print(f"Catalog       : {uc_catalog}")
print(f"BRZ Schema    : {schema_brz}")
print(f"BRZ Volume    : {volume_brz}")
print(f"SILVER Schema : {schema_slv}")
print(f"SILVER Volume : {volume_slv}")


# COMMAND ----------

def ensure_schema_exists(catalog: str, schema: str):
    """
    Crea l'esquema de Unity Catalog si no existeix.
    """
    spark.sql(f"""
        CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`
    """)


def ensure_volume_exists(catalog: str, schema: str, volume: str):
    """
    Crea el volum de Unity Catalog si no existeix.
    """
    spark.sql(f"""
        CREATE VOLUME IF NOT EXISTS `{catalog}`.`{schema}`.`{volume}`
    """)


def ensure_schema_and_volume(
    catalog: str,
    schema: str,
    volume: str | None = None
):
    """
    Crea l'esquema i, opcionalment, el volum.
    Si volume és None o buit, NO intenta crear cap volum.
    """
    ensure_schema_exists(catalog, schema)

    if volume:  # només si està informat
        ensure_volume_exists(catalog, schema, volume)

ensure_schema_and_volume(
    uc_catalog,
    schema_slv,
    None
)


# COMMAND ----------

def copy_table_uc(
    source_catalog,
    source_schema,
    source_table,
    target_catalog,
    target_schema,
    target_table=None,
    mode="overwrite"
):
    if target_table is None:
        target_table = source_table

    print(f"Copying table {source_catalog}.{source_schema}.{source_table} "
          f"→ {target_catalog}.{target_schema}.{target_table}")

    df = spark.table(f"`{source_catalog}`.`{source_schema}`.`{source_table}`")
    df.write.mode(mode).saveAsTable(
        f"`{target_catalog}`.`{target_schema}`.`{target_table}`"
    )


# COMMAND ----------

def copy_all_tables_uc(
    source_catalog,
    source_schema,
    target_catalog,
    target_schema,
    mode="overwrite"
):
    tables = spark.sql(
        f"SHOW TABLES IN `{source_catalog}`.`{source_schema}`"
    ).collect()

    for t in tables:
        copy_table_uc(
            source_catalog,
            source_schema,
            t.tableName,
            target_catalog,
            target_schema,
            mode=mode
        )


# COMMAND ----------

def copy_volume_uc(
    source_catalog,
    source_schema,
    source_volume,
    target_catalog,
    target_schema,
    target_volume,
    overwrite=False
):
    source_path = f"/Volumes/{source_catalog}/{source_schema}/{source_volume}"
    target_path = f"/Volumes/{target_catalog}/{target_schema}/{target_volume}"

    dbutils.fs.cp(
        source_path,
        target_path,
        recurse=True
    )


# COMMAND ----------

def escape_sql(text):
    return text.replace("'", "''") if text else text


def copy_uc_metadata(
    catalog,
    source_schema,
    target_schema,
    table_name,
    copy_properties=True,
    copy_column_comments=True,
):
    source_table = f"{catalog}.{source_schema}.{table_name}"
    target_table = f"{catalog}.{target_schema}.{table_name}"

    # -------------------------------------------------
    # 1. TABLE COMMENT (via TBLPROPERTIES)
    # -------------------------------------------------
    props = spark.sql(f"SHOW TBLPROPERTIES {source_table}").collect()

    table_comment = None
    for p in props:
        if p.key == "comment":
            table_comment = p.value
            break

    if table_comment:
        spark.sql(
            f"COMMENT ON TABLE {target_table} IS '{escape_sql(table_comment)}'"
        )

    # -------------------------------------------------
    # 2. COLUMN COMMENTS
    # -------------------------------------------------
    if copy_column_comments:
        columns = spark.sql(f"DESCRIBE {source_table}").collect()

        for col in columns:
            col_name = col["col_name"]
            col_comment = col["comment"]

            # filtrem files no-columna
            if (
                col_name
                and col_comment
                and not col_name.startswith("#")
            ):
                spark.sql(
                    f"""
                    ALTER TABLE {target_table}
                    ALTER COLUMN {col_name}
                    COMMENT '{escape_sql(col_comment)}'
                    """
                )

    # -------------------------------------------------
    # 3. OTHER TABLE PROPERTIES
    # -------------------------------------------------
    if copy_properties:
        for p in props:
            if p.key not in ("comment",) and not p.key.startswith("transient_"):
                spark.sql(
                    f"""
                    ALTER TABLE {target_table}
                    SET TBLPROPERTIES ('{p.key}' = '{escape_sql(p.value)}')
                    """
                )


# COMMAND ----------

def promote_bronze_to_silver(
    catalog: str,
    bronze_schema: str,
    silver_schema: str,
    tables: list[str] | None = None,
    bronze_volumes: list[str] | None = None,
    table_mode: str = "overwrite",
    copy_tables: bool = True,
    copy_metadata: bool = True,
    copy_volumes: bool = True,
):
    """
    Promou dades de BRONZE a SILVER dins del mateix Unity Catalog.

    Paràmetres:
    - tables: llista de taules a copiar (si None → totes)
    - copy_tables: copia les taules
    - copy_metadata: copia comentaris i propietats
    - copy_volumes: copia volums
    """

    # 1. Determinar quines taules copiar
    if tables is None:
        tables = [
            t.tableName
            for t in spark.sql(f"SHOW TABLES IN {catalog}.{bronze_schema}").collect()
        ]

    # 2. Copy tables
    if copy_tables:
        for table in tables:
            spark.sql(f"""
                CREATE OR REPLACE TABLE {catalog}.{silver_schema}.{table}
                AS SELECT * FROM {catalog}.{bronze_schema}.{table}
            """)

    # 3. Copy metadata
    if copy_tables and copy_metadata:
        for table in tables:
            copy_uc_metadata(
                catalog=catalog,
                source_schema=bronze_schema,
                target_schema=silver_schema,
                table_name=table
            )

    # 4. Copy volumes
    if copy_volumes and bronze_volumes:
        for vol in bronze_volumes:
            copy_volume_uc(
                catalog,
                bronze_schema,
                vol,
                catalog,
                silver_schema,
                vol
            )

# COMMAND ----------

promote_bronze_to_silver(
    catalog=uc_catalog,
    bronze_schema=schema_brz,
    silver_schema=schema_slv,
    bronze_volumes=[volume_brz],
    tables = [table_name],
    table_mode="overwrite",
    copy_tables=True,
    copy_metadata=True,
    copy_volumes=False,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Metadades