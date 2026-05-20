# Databricks notebook source
# %pip install -U -qqqq databricks-langchain[memory] uv databricks-agents mlflow-skinny[databricks]
# dbutils.library.restartPython()


# COMMAND ----------

dbutils.widgets.text("lake_base_name", '',label="Lake base name")
lake_base_name = dbutils.widgets.get("lake_base_name")


# COMMAND ----------

# Time Sleep for evaluation
dbutils.widgets.text("finops_tag", "", "finops_tag")
finops_tag = dbutils.widgets.get("finops_tag") if dbutils.widgets.get("finops_tag") else None

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.database import DatabaseInstance

# Initialize the Workspace client
w = WorkspaceClient()

# Create a database instance
instance = w.database.create_database_instance(
    DatabaseInstance(
        name=lake_base_name,
        capacity="CU_1",
    )
)

print(f"Created database instance: {instance.name}")
