# Databricks notebook source
import os
import re
from pyspark.sql.types import StructType, StructField, StringType

# COMMAND ----------

# Where to save the model in UC
dbutils.widgets.text("catalog", '',label="Catalog")
dbutils.widgets.text("schema_gld", '',label="Schema Gold")
dbutils.widgets.text("table_name_eval_dataset", '',label="Evaluation table name")


catalog = dbutils.widgets.get("catalog")
schema_gld = dbutils.widgets.get("schema_gld")
table_evaluation = dbutils.widgets.get("table_name_eval_dataset")

# COMMAND ----------

# Dataset d'avaluació per al Cercador d'Experts de Qualitat del CTTI

data = [
    (1, "Qui és expert en intel·ligència artificial a l'àrea de Qualitat i Metodologies?",
     "En Sergi Puig i Bertol és enginyer d'IA a l'àrea de Qualitat i Metodologies. És expert en IA, desenvolupament d'agents d'IA, el Model de Qualitat d'Intel·ligència Artificial (MQIA) i el Model de Governança de la IA.",
     "expert_ia"),

    (2, "Qui pot ajudar amb temes de DevSecOps?",
     "L'Abel García Borrego és gestor de Qualitat a l'àrea de Qualitat i Metodologies. És expert en el Marc d'Automatització de Testing (MAT) i en tecnologies DevSecOps.",
     "expert_devsecops"),

    (3, "Quin és el correu del Cap d'Àrea de Qualitat i Metodologies?",
     "El Cap d'Àrea de Qualitat i Metodologies és l'Antoni Lunar Mauri i el seu correu electrònic és antoni.lunar@gencat.cat.",
     "contacte_cap_area"),

    (4, "Qui treballa en experiència d'usuari?",
     "Hi ha dues persones expertes en experiència d'usuari a l'àrea de Qualitat i Metodologies: l'Eva Gumà Martínez i la Cristina Vila Gydé. Ambdues són consultores especialitzades en disseny d'experiència d'usuari.",
     "expert_ux"),

    (5, "Qui està desenvolupant el model de Governança de la IA?",
     "Hi ha diverses persones treballant en el model de Governança de la IA: en Sergi Puig i Bertol (enginyer d'IA), la Cinta Carot Gracia i en Soulayman Haouari Mellas El Alluch (ambdós estudiants en pràctiques).",
     "governanca_ia"),

    (6, "Qui és expert en metodologies àgils i SCRUM?",
     "La Maria Doltra Magarolas és gestora de Qualitat a l'àrea de Qualitat i Metodologies. És experta en metodologies Agile, SCRUM i visió a producte.",
     "expert_agile"),

    (7, "Qui s'encarrega del Baròmetre Integral de Qualitat (BIQ)?",
     "La Cristina Viguera Soriano és gestora de Qualitat a l'àrea de Qualitat i Metodologies. És experta en el Baròmetre Integral de Qualitat (BIQ) i en enginyeria.",
     "expert_biq"),

    (8, "Qui treballa en la Hackató del MAT 2?",
     "Hi ha diverses persones implicades en la Hackató del MAT 2: l'Abel García Borrego (ajudant en el desenvolupament), en Sergi Puig i Bertol (ajudant), la Cinta Carot Gracia (organitzant) i en Soulayman Haouari Mellas El Alluch (organitzant).",
     "hackato_mat"),

    (9, "Qui és expert en qualitat a Drets Socials?",
     "En Jordi Llorens Valdés és gestor de Qualitat a l'àrea de Qualitat i Metodologies. És expert en la Qualitat a Drets Socials.",
     "expert_drets_socials"),

    (10, "Quins estudiants en pràctiques hi ha a l'àrea de Qualitat i Metodologies?",
     "Hi ha dos estudiants en pràctiques: la Cinta Carot Gracia, que treballa en Governança de la IA, la Hackató del MAT 2 i el seu TFG sobre l'Agent d'IA del Baròmetre Integral de Qualitat (ABIQ); i en Soulayman Haouari Mellas El Alluch, que treballa en Governança de la IA, la Hackató del MAT 2 i el seu TFG sobre l'Agent de Qualitat d'Intel·ligència Artificial (AQIA).",
     "estudiants_practiques")
]

# COMMAND ----------

df_spark = spark.createDataFrame(
    data,
    schema=["id", "pregunta", "resposta", "categoria"]
)

# COMMAND ----------

table_name = f"{catalog}.{schema_gld}.{table_evaluation}"
df_spark.write.format("delta").mode("overwrite").saveAsTable(table_name)