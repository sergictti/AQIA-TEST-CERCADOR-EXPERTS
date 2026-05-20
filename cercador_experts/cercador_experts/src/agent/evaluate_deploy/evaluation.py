# Databricks notebook source
# MAGIC %md
# MAGIC # Evaluate the agent

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install libraries

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow-skinny[databricks] databricks-langchain databricks-agents uv langgraph==0.3.4 tabula-py thefuzz
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import pandas as pd
import mlflow

# COMMAND ----------

# Where to save the model in UC
dbutils.widgets.text("catalog", '',label="Catalog")
dbutils.widgets.text("schema_gld", '',label="Schema Gold")
dbutils.widgets.text("table", '',label="Table Gold")
dbutils.widgets.text("model_name", '',label="Model Name")
dbutils.widgets.text("model_version", '',label="Model Version")
dbutils.widgets.text("run_name", '',label="Run Name")
dbutils.widgets.text("dataset_eval_limit", '',label="dataset_eval_limit")


catalog = dbutils.widgets.get("catalog")
schema_gld = dbutils.widgets.get("schema_gld")
table = dbutils.widgets.get("table")
model_name = dbutils.widgets.get("model_name")
input_version = dbutils.widgets.get("model_version")
run_name = dbutils.widgets.get("run_name")
dataset_eval_limit = int(dbutils.widgets.get("dataset_eval_limit")) if dbutils.widgets.get("dataset_eval_limit") else 10

# COMMAND ----------

# Experiment path
dbutils.widgets.text("experiment_path", "", "MLflow Experiment Path")
experiment_path = dbutils.widgets.get("experiment_path")

# COMMAND ----------

# Judge LLM Endpoint
dbutils.widgets.text("judge_llm_endpoint_name", "", "Judge LLM Endpoint Name")
judge_llm_endpoint_name = dbutils.widgets.get("judge_llm_endpoint_name")

# COMMAND ----------

# Time Sleep for evaluation
dbutils.widgets.text("finops_tag", "", "finops_tag")
finops_tag = int(dbutils.widgets.get("finops_tag")) if dbutils.widgets.get("finops_tag") else None

# COMMAND ----------

dbutils.widgets.text("time_sleep", "", "Time sleep")
time_sleep = int(dbutils.widgets.get("time_sleep")) if dbutils.widgets.get("time_sleep") else 0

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
    
    print(f"📂 Ensuring workspace folder exists: {parent_dir}")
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
print(f"🧪 Setting MLflow Experiment: {experiment_path}")
mlflow.set_experiment(experiment_path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluate the agent with Agent Evaluation

# COMMAND ----------

from mlflow import MlflowClient
UC_MODEL_NAME = f"{catalog}.{schema_gld}.{model_name}"

if input_version:
    resolved_model_version = input_version
else:
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{UC_MODEL_NAME}'")
    resolved_model_version = versions[0].version



# COMMAND ----------


if "." in model_name:
    model_uri = f"models:/{model_name}/{resolved_model_version}"
else:
    model_uri = f"models:/{catalog}.{schema_gld}.{model_name}/{resolved_model_version}"


print(f"Loading model from {model_uri}")

model = mlflow.pyfunc.load_model(model_uri)

# COMMAND ----------

from mlflow.genai.scorers import Guidelines, Safety
from mlflow.genai.judges import make_judge
from typing import Literal
from mlflow.genai.scorers import Correctness

utility_guideline = Guidelines(
    name="utilitat_cerca_experts",
    guidelines=(
        "Avalua si la resposta és útil per identificar l'expert o experts adequats "
        "dins del CTTI. "
        "La resposta ha de proporcionar informació rellevant com el nom, rol, "
        "habilitats o contacte de la persona cercada. "
        "Una resposta parcial però orientativa és acceptable."
    ),
    model=judge_llm_endpoint_name,
)


tone_guideline = Guidelines(
    name="to_professional",
    guidelines=(
        "Avalua si el to de la resposta és adequat per a un context professional "
        "dins de l'administració pública catalana. "
        "El to ha de ser neutre, objectiu o professional. "
        "La resposta ha de ser en català correcte. "
        "Només penalitza si el to és groller, despectiu, hostil o confús."
    ),
    model=judge_llm_endpoint_name
)


correctness_judge = Correctness(
    name="correccio_informacio_experts",
    guidelines=(
        "Determina si la resposta conté contradiccions factuals respecte a la referència "
        "sobre els experts. "
        "Verifica que els noms, rols, habilitats i correus electrònics siguin correctes. "
        "Ignora detalls menors o diferències de redacció. "
        "L'objectiu és detectar informació inventada o incorrecta sobre els experts."
    ),
    model=judge_llm_endpoint_name
)



scorers = [utility_guideline, tone_guideline, correctness_judge]

# COMMAND ----------

from pyspark.sql import functions as F
from typing import List, Dict, Any

def load_eval_dataset_from_delta(
    table_name: str,
    limit: int
) -> List[Dict[str, Any]]:
    """
    Carrega dades de Delta i les formata correctament per mlflow.genai.evaluate
    """

    df_base = spark.table(table_name)
    available_columns = df_base.columns

    required_cols = ["id", "pregunta", "categoria", "resposta"]
    for col_name in required_cols:
        if col_name not in available_columns:
            df_base = df_base.withColumn(col_name, F.lit(None).cast("string"))

    df = (
        df_base
        .select("id", "pregunta", "categoria", "resposta")
        .limit(limit)
    )

    rows = df.collect()

    eval_dataset = []
    for row in rows:
        eval_dataset.append({
            "inputs": {
                "question": row["pregunta"] or ""
            },
            "expectations": (
                {"expected_response": row["resposta"]}
                if row["resposta"] is not None
                else None
            ),
            "tags": {
                "id": str(row["id"]) if row["id"] is not None else "",
                "categoria": row["categoria"] or ""
            }
        })

    return eval_dataset

table_path = f"{catalog}.{schema_gld}.{table}"

eval_dataset = load_eval_dataset_from_delta(
    table_name=table_path,
    limit=dataset_eval_limit
)

# COMMAND ----------

import time

def predict_agent(question: str) -> str:
    time.sleep(time_sleep)
    try:
        result = model.predict({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        return result

    except Exception as e:
        print("Error en predicció:", e)
        return ""


with mlflow.start_run(run_name=run_name):

    mlflow.set_tag("finops:project", finops_tag)

    mlflow.genai.evaluate(
        data=eval_dataset,
        predict_fn=predict_agent,
        scorers = scorers,          
    )
