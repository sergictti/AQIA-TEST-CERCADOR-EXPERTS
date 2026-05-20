# Databricks notebook source
# MAGIC %pip install -U -qqqq mlflow-skinny[databricks] databricks-langchain databricks-agents uv langgraph==0.3.4
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", '',label="Catalog")
dbutils.widgets.text("schema_gld", '',label="Schema Gold")

catalog = dbutils.widgets.get("catalog")
schema_gld = dbutils.widgets.get("schema_gld")

dbutils.widgets.text("model_name", "")
dbutils.widgets.text("model_version", "")

model_name = dbutils.widgets.get("model_name")
model_version = dbutils.widgets.get("model_version")

dbutils.widgets.text("serving_endpoint_name", "")
serving_endpoint_name = dbutils.widgets.get("serving_endpoint_name")

dbutils.widgets.text("experiment_deploy_path", "")
experiment_deploy_path = dbutils.widgets.get("experiment_deploy_path")

# COMMAND ----------

model_UC = f"{catalog}.{schema_gld}.{model_name}"

# COMMAND ----------

dbutils.widgets.text("finops_tag", "", "finops_tag")
finops_tag = dbutils.widgets.get("finops_tag") if dbutils.widgets.get("finops_tag") else None

# COMMAND ----------

from mlflow import MlflowClient

if model_version:
    resolved_model_version = model_version
else:
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_UC}'")
    resolved_model_version = versions[0].version

# COMMAND ----------

if "." in model_name:
    model_UC = model_name
else:
    model_UC = f"{catalog}.{schema_gld}.{model_name}"

# COMMAND ----------

# Set up experiment
import os
from databricks.sdk import WorkspaceClient
import mlflow
# ENSURE PARENT FOLDER EXISTS
# We use the Databricks SDK to create the folder structure (mkdir -p behavior)
def ensure_experiment_folder_exists(path: str):
    w = WorkspaceClient()
    
    # Get the directory path (e.g., "/Shared/Experiments" from "/Shared/Experiments/my_agent")
    parent_dir = os.path.dirname(path)
    
    print(f"📂 Ensuring workspace folder exists: {parent_dir}")
    try:
        # 'mkdirs' creates all missing parent directories automatically
        w.workspace.mkdirs(parent_dir)
    except Exception as e:
        print(f"⚠️ Warning: Could not create folder {parent_dir}. "
              f"If it exists, ignore this. Error: {e}")

# Run the helper
ensure_experiment_folder_exists(experiment_deploy_path)

# 3. SET EXPERIMENT
# Now that the folder exists, this will succeed and create the experiment if needed
mlflow.set_experiment(experiment_deploy_path)

# COMMAND ----------

from databricks import agents

tags = {}
if finops_tag:
    tags["finops"] = finops_tag

deployment_info = agents.deploy(
    model_name=model_UC, 
    model_version=resolved_model_version, 
    endpoint_name=serving_endpoint_name,
)
