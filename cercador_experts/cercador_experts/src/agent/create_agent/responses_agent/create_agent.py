# Databricks notebook source
# MAGIC %pip install -U -qqqq databricks-langchain uv databricks-agents mlflow-skinny[databricks]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# Where to save the model in UC
dbutils.widgets.text("catalog", 'dts_ctti_pre',label="Catalog")
dbutils.widgets.text("schema_gld", 'rag_cercador_experts',label="Schema")
dbutils.widgets.text("model_name", 'cercador_experts_model',label="Model Name")

catalog = dbutils.widgets.get("catalog")
schema_gld = dbutils.widgets.get("schema_gld")
model_name = dbutils.widgets.get("model_name")

# COMMAND ----------

# LLM Endpoint
dbutils.widgets.text("llm_endpoint_model_name", "databricks-gpt-oss-120b", "LLM model name")
llm_endpoint_model_name = dbutils.widgets.get("llm_endpoint_model_name")


# COMMAND ----------

# Lakebase NO disponible en aquest workspace - agent sense memòria

# COMMAND ----------

# Tools RAG indexes
## TODO add all the rag indexes
dbutils.widgets.text("rag_index_docs", "dts_ctti_pre.rag_cercador_experts.experts_index", "Tool RAG Index Name 01")

tool_rag_name_01 = dbutils.widgets.get("rag_index_docs")




# COMMAND ----------

# Experiment path
dbutils.widgets.text("experiment_path", "/Shared/[Cercador Experts] Experiment deployment", "MLflow Experiment Path")
experiment_path = dbutils.widgets.get("experiment_path")

# COMMAND ----------

uc_schema = f"{catalog}.{schema_gld}"
UC_MODEL_NAME = f"{catalog}.{schema_gld}.{model_name}"


# COMMAND ----------

import shutil

shutil.copy("plantilla_agent.py", "agent.py")
shutil.copy("plantilla_tools.py", "tools.py")

# COMMAND ----------

# Define files and the mapping of placeholders to actual values
replacements = {
    "agent.py": {
        "plantilla_variable_llm_endpoint_name": llm_endpoint_model_name,
    },
    "tools.py": {
        "plantilla_variable_tool_rag_index_name_01": tool_rag_name_01,
    }
}

# COMMAND ----------

import os

for filename, changes in replacements.items():
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            content = f.read()
        
        for placeholder, actual_value in changes.items():
            content = content.replace(placeholder, actual_value)
        
        with open(filename, 'w') as f:
            f.write(content)

# COMMAND ----------

import mlflow
from mlflow.models.resources import DatabricksFunction, DatabricksServingEndpoint
from unitycatalog.ai.langchain.toolkit import UnityCatalogTool
from pkg_resources import get_distribution
from tools import tools

from databricks_langchain import (
    ChatDatabricks,
    UCFunctionToolkit,
    VectorSearchRetrieverTool,
)
resources = []
for tool in tools:
    if isinstance(tool, VectorSearchRetrieverTool):
        resources.extend(tool.resources)
    elif isinstance(tool, UnityCatalogTool):
        resources.append(DatabricksFunction(function_name=tool.uc_function_name))

# COMMAND ----------

# Set up experiment
import os
from databricks.sdk import WorkspaceClient

# ENSURE PARENT FOLDER EXISTS
# We use the Databricks SDK to create the folder structure (mkdir -p behavior)
def ensure_experiment_folder_exists(path: str):
    w = WorkspaceClient()
    
    # Get the directory path (e.g., "/Shared/Experiments" from "/Shared/Experiments/my_agent")
    parent_dir = os.path.dirname(path)
    
    try:
        # 'mkdirs' creates all missing parent directories automatically
        w.workspace.mkdirs(parent_dir)
    except Exception as e:
        print(f"⚠️ Warning: Could not create folder {parent_dir}. "
              f"If it exists, ignore this. Error: {e}")

# Run the helper
ensure_experiment_folder_exists(experiment_path)

# 3. SET EXPERIMENT
# Now that the folder exists, this will succeed and create the experiment if needed


# COMMAND ----------

with mlflow.start_run(run_name="Run - Creació de l'agent"):
    logged_agent_info = mlflow.pyfunc.log_model(
        name=model_name,
        python_model="agent.py",
        code_paths=["tools.py", "system_prompt.py"],
        resources=resources,

        pip_requirements=[
            f"databricks-connect=={get_distribution('databricks-connect').version}",
            f"mlflow=={get_distribution('mlflow').version}",
            f"databricks-langchain=={get_distribution('databricks-langchain').version}",
            f"langgraph=={get_distribution('langgraph').version}",
            "langchain-openai>=0.1.0",
        ],
    )

# COMMAND ----------

# Register the model to UC
mlflow.set_registry_uri("databricks-uc")

uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, name=UC_MODEL_NAME
)
