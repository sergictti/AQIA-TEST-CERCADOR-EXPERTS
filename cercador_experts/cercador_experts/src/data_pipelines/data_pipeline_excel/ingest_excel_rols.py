# Databricks notebook source
# MAGIC %md
# MAGIC # Pipeline de dades: Ingesta d'experts des d'Excel
# MAGIC
# MAGIC Aquest notebook llegeix el fitxer `rols-qualitat.xlsx`, transforma cada fila en un document textual,
# MAGIC crea una taula Delta i genera un index de Vector Search per a la cerca semàntica d'experts.

# COMMAND ----------

# MAGIC %pip install -U openpyxl pandas databricks-vectorsearch databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Paràmetres d'entrada

# COMMAND ----------

# Unity Catalog
dbutils.widgets.text("catalog", "dts_ctti_pre", label="Catalog")
dbutils.widgets.text("schema_gld", "rag_cercador_experts", label="Schema")
dbutils.widgets.text("table_index_name", "experts_index", label="Table & Index name")

# Vector Search
dbutils.widgets.text("vector_search_endpoint", "vs-cercador-experts-sp", label="Vector Search Endpoint")

# Embedding
dbutils.widgets.text("embedding_model", "databricks-gte-large-en", label="Embedding Model")

catalog = dbutils.widgets.get("catalog")
schema_gld = dbutils.widgets.get("schema_gld")
table_index_name = dbutils.widgets.get("table_index_name")
vector_search_endpoint = dbutils.widgets.get("vector_search_endpoint")
embedding_model = dbutils.widgets.get("embedding_model")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Crear esquema Gold si no existeix

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema_gld}`")
print(f"Schema assegurat: {catalog}.{schema_gld}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Llegir el fitxer Excel i transformar les dades

# COMMAND ----------

import pandas as pd
import hashlib
import os

# Localitzar el fitxer Excel dins del projecte
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
project_root = notebook_path.split("/data_pipelines/")[0]
base_path = f"/Workspace{project_root}"
excel_path = os.path.join(base_path, "data", "rols-qualitat.xlsx")

print(f"Llegint fitxer: {excel_path}")

# Llegir l'Excel
df_excel = pd.read_excel(excel_path, engine="openpyxl")
print(f"Files llegides: {len(df_excel)}")
print(f"Columnes: {list(df_excel.columns)}")
display(df_excel)

# COMMAND ----------

# Transformar cada fila en un document textual per a la cerca semàntica
records = []

for idx, row in df_excel.iterrows():
    nom = str(row.get("NOM", "")).strip()
    adreca = str(row.get("ADREÇA", "")).strip()
    rol = str(row.get("ROL", "")).strip()
    area = str(row.get("ÀREA", "")).strip()
    skills = str(row.get("SKILLS", "")).strip()
    metadata = str(row.get("METADATA", "")).strip()

    # Generar text representatiu combinant tots els camps
    content = (
        f"Nom: {nom}\n"
        f"Rol: {rol}\n"
        f"Àrea: {area}\n"
        f"Habilitats: {skills}\n"
        f"Descripció: {metadata}\n"
        f"Contacte: {adreca}"
    )

    # Generar un chunk_id únic basat en el contingut
    chunk_id = hashlib.md5(content.encode("utf-8")).hexdigest()

    records.append({
        "chunk_id": chunk_id,
        "content_chunked": content,
        "doc_uri": adreca,
        "page_title": nom,
        "section": rol,
    })

df_chunks = pd.DataFrame(records)
print(f"Documents generats: {len(df_chunks)}")
display(df_chunks)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escriure la taula Delta a Gold

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType

# Definir l'esquema
schema = StructType([
    StructField("chunk_id", StringType(), False),
    StructField("content_chunked", StringType(), False),
    StructField("doc_uri", StringType(), True),
    StructField("page_title", StringType(), True),
    StructField("section", StringType(), True),
])

# Crear Spark DataFrame
df_spark = spark.createDataFrame(df_chunks, schema=schema)

# Nom complet de la taula
chunked_table = f"{catalog}.{schema_gld}.{table_index_name}_docs_chunked"

# Escriure la taula Delta
df_spark.write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(chunked_table)

print(f"Taula creada: {chunked_table}")
print(f"Files escrites: {spark.table(chunked_table).count()}")

# Habilitar Change Data Feed per a la sincronització de l'índex
spark.sql(f"ALTER TABLE {chunked_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print("Change Data Feed habilitat.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Afegir metadades a la taula

# COMMAND ----------

# DBTITLE 1,Afegir metadades a la taula
spark.sql(f"""
COMMENT ON TABLE {chunked_table}
IS 'Taula amb informació dels experts de l''àrea de Qualitat i Metodologies del CTTI, preparada per a cerca semàntica (RAG).'
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
SET TBLPROPERTIES (
  'domain' = 'qualitat_metodologies',
  'data_source' = 'rols-qualitat.xlsx',
  'data_type' = 'experts_profiles',
  'usage' = 'rag_retrieval',
  'language' = 'ca',
  'owner_team' = 'qualitat_metodologies_ctti'
)
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
ALTER COLUMN chunk_id
COMMENT 'Identificador únic del registre d''expert, generat a partir del contingut.'
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
ALTER COLUMN content_chunked
COMMENT 'Text complet amb la informació de l''expert: nom, rol, habilitats, descripció i contacte.'
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
ALTER COLUMN doc_uri
COMMENT 'Adreça de correu electrònic de l''expert.'
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
ALTER COLUMN page_title
COMMENT 'Nom complet de l''expert.'
""")

spark.sql(f"""
ALTER TABLE {chunked_table}
ALTER COLUMN section
COMMENT 'Rol o càrrec de l''expert dins l''àrea.'
""")

print("Metadades afegides correctament.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Crear l'index de Vector Search

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()

vector_index_name = f"{catalog}.{schema_gld}.{table_index_name}"

# Comprovar si l'índex ja existeix
try:
    existing_index = vsc.get_index(
        endpoint_name=vector_search_endpoint,
        index_name=vector_index_name
    )
    print(f"L'index {vector_index_name} ja existeix. Sincronitzant...")
    existing_index.sync()
    print("Sincronització iniciada.")

except Exception as e:
    print(f"Creant nou index: {vector_index_name}")
    
    vsc.create_delta_sync_index(
        endpoint_name=vector_search_endpoint,
        index_name=vector_index_name,
        source_table_name=chunked_table,
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="content_chunked",
        embedding_model_endpoint_name=embedding_model,
    )
    
    print(f"Index creat: {vector_index_name}")
    print("NOTA: La sincronització i generació d'embeddings es realitza en segon pla.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resum

# COMMAND ----------

print("=" * 60)
print("RESUM DE LA INGESTA")
print("=" * 60)
print(f"Taula Delta:        {chunked_table}")
print(f"Index Vector Search: {vector_index_name}")
print(f"Endpoint VS:        {vector_search_endpoint}")
print(f"Model embedding:    {embedding_model}")
print(f"Experts processats: {len(records)}")
print("=" * 60)
