# Databricks notebook source
# MAGIC %pip install -U \
# MAGIC   "pydantic>=2.9.2" \
# MAGIC   "mlflow>=2.18.0" \
# MAGIC   "databricks-sdk" \
# MAGIC   "databricks-vectorsearch" \
# MAGIC   "pymupdf4llm==0.0.5" \
# MAGIC   "pymupdf==1.24.13" \
# MAGIC   "markdownify==0.12.1" \
# MAGIC   "huggingface-hub>=0.23.0" \
# MAGIC   "transformers==4.51.0" \
# MAGIC   "tiktoken==0.7.0" \
# MAGIC   "langchain-text-splitters==0.2.0" \
# MAGIC   "pypandoc_binary==1.13" \
# MAGIC   "pyyaml"
# MAGIC
# MAGIC
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
import os

src_path = os.path.abspath(os.path.join(os.getcwd(), "../.."))
if src_path not in sys.path:
    sys.path.append(src_path)
print(src_path)
from data_pipelines.utils.utils import *


# COMMAND ----------

# MAGIC %pip list
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC # Input variables

# COMMAND ----------

# Unity Catalog
dbutils.widgets.text("catalog", "", "Catalog")

# SILVER (input)
dbutils.widgets.text("schema_slv", "", "SILVER Schema")
dbutils.widgets.text("table_slv", "", "SILVER Table")

# GOLD (output)
dbutils.widgets.text("schema_gld", "", "GOLD Schema")

# Vector Search
dbutils.widgets.text("vector_search_endpoint", "", "Vector Search Endpoint")

dbutils.widgets.text("vector_search_endpoint", "", "Vector Search Endpoint")

dbutils.widgets.text("table_name", "", "Table name")
dbutils.widgets.text("index_name", "", "Index Name")

catalog = dbutils.widgets.get("catalog")

schema_slv = dbutils.widgets.get("schema_slv")
table_slv = dbutils.widgets.get("table_slv")

schema_gld = dbutils.widgets.get("schema_gld")

vector_search_endpoint = dbutils.widgets.get("vector_search_endpoint")

table_name = dbutils.widgets.get("table_name")
table_index_name = dbutils.widgets.get("index_name")




# COMMAND ----------



# COMMAND ----------

# Time Sleep for evaluation
dbutils.widgets.text("finops_tag", "", "finops_tag")
finops_tag = dbutils.widgets.get("finops_tag") if dbutils.widgets.get("finops_tag") else None

# COMMAND ----------

# Data pipeline configuration
dbutils.widgets.text("embedding_model", "databricks-gte-large-en", "Embedding Model")
dbutils.widgets.text("chunk_size", "500", "Chunk Size")
dbutils.widgets.text("chunk_overlap", "150", "Chunk Overlap")

embedding_model_endpoint = dbutils.widgets.get("embedding_model")
chunk_size_tokens = int(dbutils.widgets.get("chunk_size"))
chunk_overlap_tokens = int(dbutils.widgets.get("chunk_overlap"))

# COMMAND ----------

# Chunking
dbutils.widgets.text("num_partitions_chunking", "50", "Num partitions chunking")

NUM_PARTITIONS_CHUNKING=int(dbutils.widgets.get("num_partitions_chunking"))

# COMMAND ----------

# MAGIC %md
# MAGIC # Ensure GLD schema exists otherwise create it

# COMMAND ----------

def ensure_gold_schema_exists(catalog: str, schema_gld: str):
    """
    Ensure that the GOLD schema exists in Unity Catalog.
    Creates it if it does not exist.
    """
    if not catalog or not schema_gld:
        raise ValueError("Catalog and GOLD schema must be provided")

    spark.sql(f"""
        CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema_gld}`
    """)


# COMMAND ----------

ensure_gold_schema_exists(
    catalog,
    schema_gld
)


# COMMAND ----------

# MAGIC %md
# MAGIC # 📂 Destination configuration

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ ✏️ Configure the data pipeline's output location.

# COMMAND ----------

# Output configuration
output_config = DataPipelineOutputConfig(
    # Required parameters
    #uc_catalog_name=uc_catalog_name, # usually same as source volume catalog, by default is the same as the source volume catalog
    #uc_schema_name=uc_schema_gld_name, # usually same as source volume schema, by default is the same as the source volume schema
    #base_table_name=uc_table_slv_name, # usually similar / same as the source volume name; by default, is the same as the volume_name
    #vector_search_endpoint=vector_search_endpoint, # Vector Search endpoint to store the index
    
    chunked_docs_table=f"{catalog}.{schema_gld}.{table_name}_docs_chunked",
    parsed_docs_table=f"{catalog}.{schema_gld}.{table_name}_parsed_docs",
    vector_index=f"{catalog}.{schema_gld}.{table_index_name}",
    vector_search_endpoint=vector_search_endpoint,

    # Optional parameters, showing defaults
    # docs_table_postfix="docs",                   # (Optional) default value is `docs`
    # chunked_table_postfix="chunked",        # (Optional) default value is `docs_chunked`
    #vector_index_postfix="chunked_index",   # (Optional) default value is `docs_chunked_index`
    #version_suffix= version_suffix                        # (Optional) default is None                   # default is None

    # Output tables / indexes follow this naming convention:
    # {uc_catalog_name}.{uc_schema_name}.{base_table_name}_{docs_table_postfix}__{version_suffix}
    # {uc_catalog_name}.{uc_schema_name}.{base_table_name}_{chunked_table_postfix}__{version_suffix}
    # {uc_catalog_name}.{uc_schema_name}.{base_table_name}_{vector_index_postfix}__{version_suffix}
)

# Alternatively, you can directly pass in the Unity Catalog locations of the tables / indexes
# output_config = DataPipelineOutputConfig(
#     chunked_docs_table="catalog.schema.docs_chunked",
#     parsed_docs_table="catalog.schema.parsed_docs",
#     vector_index="catalog.schema.docs_chunked_index",
#     vector_search_endpoint="REPLACE_ME",
# )

# Check Unity Catalog locations exists
is_valid, msg = output_config.validate_catalog_and_schema()
if not is_valid:
    raise Exception(msg)

# Check Vector Search endpoint exists
is_valid, msg = output_config.create_or_validate_vector_search_endpoint()
if not is_valid:
    raise Exception(msg)

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ ✏️ Configure chunk size and embedding model

# COMMAND ----------

chunking_config = RecursiveTextSplitterChunkingConfig(
    embedding_model_endpoint=embedding_model_endpoint,  # A Model Serving endpoint supporting the /llm/v1/embeddings task
    chunk_size_tokens=chunk_size_tokens,
    chunk_overlap_tokens=chunk_overlap_tokens,
)

# Validate the embedding endpoint & chunking config
is_valid, msg = chunking_config.validate_embedding_endpoint()
if not is_valid:
    raise Exception(msg)

is_valid, msg = chunking_config.validate_chunk_size_and_overlap()
if not is_valid:
    raise Exception(msg)

# COMMAND ----------

# MAGIC %md
# MAGIC # ⌨️ Data pipeline code

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ ✏️  Compute chunks of documents

# COMMAND ----------



# COMMAND ----------

parsed_files_df = spark.table("`{}`.`{}`.`{}`".format(catalog, schema_slv, table_name)).repartition(NUM_PARTITIONS_CHUNKING)
display(parsed_files_df)

# COMMAND ----------

# Rename page_url to doc_uri
parsed_files_df = parsed_files_df.withColumnRenamed("page_url", "doc_uri")
display(parsed_files_df)

# COMMAND ----------

# Get the chunking function
recursive_character_text_splitter_fn = get_recursive_character_text_splitter(
    model_serving_endpoint=chunking_config.embedding_model_endpoint,
    chunk_size_tokens=chunking_config.chunk_size_tokens,
    chunk_overlap_tokens=chunking_config.chunk_overlap_tokens,
)

# Determine which columns to propagate from the docs table to the chunks table.

# Get the columns from the parser except for the content
# You can modify this to adjust which fields are propagated from the docs table to the chunks table.
propagate_columns = [
    column
    for column in parsed_files_df.columns
    if column != "content"
]

# COMMAND ----------

# MAGIC %md
# MAGIC #### Chunk all the parsed documents

# COMMAND ----------

# Set the TRANSFORMERS_CACHE environment variable to a writable directory
os.environ['TRANSFORMERS_CACHE'] = '/tmp/transformers_cache'

# COMMAND ----------

chunked_docs_df = chunked_docs_table = apply_chunking_fn(
    # The source documents table.
    parsed_docs_df=parsed_files_df,
    # The chunking function that takes a string (document) and returns a list of strings (chunks).
    chunking_fn=recursive_character_text_splitter_fn,
    # Choose which columns to propagate from the docs table to chunks table. `doc_uri` column is required we can propagate the original document URL to the Agent's web app.
    propagate_columns=propagate_columns,
)

# Write to Delta Table
chunked_docs_df.write.mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(output_config.chunked_docs_table)

# Get resulting table
chunked_docs_df = spark.table(output_config.chunked_docs_table)

# Show number of chunks created
print(f"Created {chunked_docs_df.count()} chunks.  Inspect `chunked_docs_df` or visit {get_table_url(output_config.chunked_docs_table)} to see the results.")

# Enable CDC feed for VS index sync
cdc_results = spark.sql(f"ALTER TABLE {output_config.chunked_docs_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# COMMAND ----------

# Show chunks
display(chunked_docs_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚫 ✏️ Create the vector index

# COMMAND ----------

is_error, msg = retriever_index_result = build_retriever_index(
    # Spark requires `` to escape names with special chars, VS client does not.
    chunked_docs_table_name=output_config.chunked_docs_table.replace("`", ""),
    vector_search_endpoint=output_config.vector_search_endpoint,
    vector_search_index_name=output_config.vector_index,

    # Must match the embedding endpoint you used to chunk your documents
    embedding_endpoint_name=chunking_config.embedding_model_endpoint,

    # Set to true to re-create the vector search endpoint when re-running the data pipeline.  If set to True, syncing will not work if re-run the pipeline and change the schema of chunked_docs_table_name.  Keeping this as False will allow Vector Search to avoid recomputing embeddings for any row with that has a chunk_id that was previously computed.
    force_delete_index_before_create=False,
)
if is_error:
    raise Exception(msg)
else:
    print("NOTE: This cell will complete before the vector index has finished syncing/embedding your chunks & is ready for queries!")
    print(f"View sync status here: {get_table_url(output_config.vector_index)}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 🚫 ✏️ Print links to view the resulting tables/index

# COMMAND ----------

print(f"Chunked docs table: {get_table_url(output_config.chunked_docs_table)}\n")
print(f"Vector search index: {get_table_url(output_config.vector_index)}\n")

# COMMAND ----------



spark.sql(f"""
COMMENT ON TABLE {output_config.chunked_docs_table}
IS 'Taula amb contingut segmentat (chunks) extret del web oficial de preinscripció universitària de Catalunya, utilitzada per a recuperació semàntica (RAG) i assistents informatius.'
""")

spark.sql(f"""
COMMENT ON TABLE {output_config.chunked_docs_table}
IS 'Taula amb contingut segmentat (chunks) extret del web oficial de preinscripció universitària de Catalunya, utilitzada per a recuperació semàntica (RAG) i assistents informatius.'
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
SET TBLPROPERTIES (
  'domain' = 'educacio_universitaria',
  'data_source' = 'universitats.gencat.cat',
  'data_type' = 'text_chunked',
  'usage' = 'rag_retrieval',
  'language' = 'ca',
  'owner_team' = 'ai_preinscripcio'
)
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
ALTER COLUMN chunk_id
COMMENT 'Identificador únic del fragment de text (chunk) utilitzat per a indexació i recuperació.'
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
ALTER COLUMN content_chunked
COMMENT 'Fragment de text extret del contingut oficial de la pàgina web, utilitzat com a context semàntic.'
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
ALTER COLUMN page_title
COMMENT 'Títol de la pàgina web d’origen del contingut.'
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
ALTER COLUMN doc_uri
COMMENT 'URL oficial del document o pàgina web d’on s’ha extret el contingut.'
""")

spark.sql(f"""
ALTER TABLE {output_config.chunked_docs_table}
ALTER COLUMN section
COMMENT 'Secció específica de la pàgina web a la qual pertany el fragment.'
""")