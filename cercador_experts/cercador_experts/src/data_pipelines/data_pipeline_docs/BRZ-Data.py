# Databricks notebook source
# Data location
dbutils.widgets.text("catalog", "", label="Catalog")
dbutils.widgets.text("schema_brz", "", label="Bronze Schema")
dbutils.widgets.text("volume_brz", "", label="Volume")
dbutils.widgets.text("data_folder", "", label="Data folder")


uc_catalog_name = dbutils.widgets.get("catalog")
uc_schema_brz_name = dbutils.widgets.get("schema_brz")
uc_volume_name = dbutils.widgets.get("volume_brz")
data_folder = dbutils.widgets.get("data_folder")


# COMMAND ----------

def create_schema_if_not_exists(catalog: str, schema: str):
    spark.sql(f"""
        CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`
    """)
def create_volume_if_not_exists(catalog: str, schema: str, volume: str):
    spark.sql(f"""
        CREATE VOLUME IF NOT EXISTS `{catalog}`.`{schema}`.`{volume}`
    """)
def create_uc_objects_if_not_exist(catalog: str, schema: str, volume: str):
    create_schema_if_not_exists(catalog, schema)
    create_volume_if_not_exists(catalog, schema, volume)


# COMMAND ----------

create_uc_objects_if_not_exist(
    uc_catalog_name,
    uc_schema_brz_name,
    uc_volume_name
)


# COMMAND ----------

import os
import shutil

# -------------------------
# Paths
# -------------------------

volume_path = f"/Volumes/{uc_catalog_name}/{uc_schema_brz_name}/{uc_volume_name}"

notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
project_root = notebook_path.split("/data_pipelines/")[0]



base_path = f"/Workspace{project_root}"
print(base_path)
source_dir = os.path.join(base_path, f"data/{data_folder}")

target_dir = volume_path

print(f"Source directory: {source_dir}")
print(f"Target directory: {target_dir}")

# -------------------------
# Ensure target exists
# -------------------------

os.makedirs(target_dir, exist_ok=True)

# -------------------------
# Copy all readable PDFs
# -------------------------

copied_files = []
skipped_files = []

for file in os.listdir(source_dir):

    if not file.lower().endswith(".pdf"):
        continue

    source_file = os.path.join(source_dir, file)
    target_file = os.path.join(target_dir, file)

    try:
        if os.path.isfile(source_file) and os.access(source_file, os.R_OK):

            shutil.copy2(source_file, target_file)
            copied_files.append(file)
            print(f"Copied: {file}")

        else:
            skipped_files.append(file)
            print(f"Skipped (no read permission): {file}")

    except Exception as e:
        skipped_files.append(file)
        print(f"Error copying {file}: {e}")

# -------------------------
# Summary
# -------------------------

print("\n--- COPY SUMMARY ---")
print(f"Copied files: {len(copied_files)}")
