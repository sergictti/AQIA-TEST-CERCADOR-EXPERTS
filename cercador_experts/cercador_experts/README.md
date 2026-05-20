# Cercador d'Experts

Agent RAG intel·ligent per a la cerca d'experts dins del CTTI (Centre de Telecomunicacions i Tecnologies de la Informació) de la Generalitat de Catalunya.

## Arquitectura

L'agent utilitza una arquitectura **RAG (Retrieval-Augmented Generation)** amb:

- **LLM**: Model de llenguatge servit a Databricks (`databricks-gpt-oss-120b`)
- **Vector Search**: Databricks Vector Search amb consultes híbrides per a la recuperació semàntica
- **LangGraph**: Framework d'agents amb suport per a memòria persistent (Lakebase)
- **MLflow**: Tracking d'experiments, registre de models i avaluació
- **Unity Catalog**: Governança de dades, models i endpoints

## Estructura del projecte

```
cercador_experts/
├── .gitignore
├── __init__.py
├── databricks.yml                          # Configuració del Databricks Asset Bundle
├── itsm-inputs.json                        # Paràmetres ITSM per a gestió de canvis
├── README.md
│
├── resources/                              # Definicions de jobs Databricks (YAML)
│   ├── app_create_feedback.yml             # Job: desplegar app de feedback
│   ├── experiments.yml                     # Experiments MLflow (deploy + evaluation)
│   ├── job_create_agent.yml                # Job: crear l'agent (amb memòria Lakebase)
│   ├── job_create_lakebase.yml             # Job: crear la instància Lakebase
│   ├── job_data_pipeline_data.yml          # Job: pipeline de dades Excel
│   ├── job_data_pipeline_scraping.yml      # Job: pipeline de scraping web (BRZ→SLV→GLD)
│   ├── job_deploy.yml                      # Job: desplegament de l'agent
│   ├── job_evaluate.yml                    # Job: avaluació de l'agent
│   └── job_ingest_evaluation.yml           # Job: ingesta del dataset d'avaluació
│
└── src/
    ├── agent/
    │   ├── create_agent/
    │   │   └── responses_agent/            # Agent amb memòria (Lakebase checkpoint)
    │   │       ├── create_agent.py         # Notebook: crea i registra l'agent a UC
    │   │       ├── create_lakebase.py      # Notebook: crea la instància Lakebase
    │   │       ├── plantilla_agent.py      # Template: lògica LangGraph (amb placeholders)
    │   │       ├── plantilla_tools.py      # Template: eines RAG (amb placeholders)
    │   │       └── system_prompt.py        # System prompt en català
    │   └── evaluate_deploy/
    │       ├── deployment.py               # Notebook: desplegament a serving endpoint
    │       └── evaluation.py               # Notebook: avaluació amb scorers personalitzats
    │
    ├── app_feedback/                       # App FastAPI per recollir feedback
    │   ├── app.py
    │   ├── app.yaml
    │   ├── README.md
    │   └── requirements.txt
    │
    ├── data/                               # Dades fonts
    │   ├── data_example/                   # Documents PDF d'exemple
    │   └── rols-qualitat.xlsx              # Excel amb informació dels experts
    │
    └── data_pipelines/                     # Pipelines de dades (arquitectura medallion)
        ├── data_pipeline_docs/             # Pipeline per a documents PDF (BRZ→SLV→GLD)
        │   ├── BRZ-Data.py
        │   ├── BRZ-SLV-Data.py
        │   └── SLV-GLD-Data.py
        ├── data_pipeline_evaluation/       # Ingesta del dataset d'avaluació
        │   └── ingest_dataset_evaluation.py
        ├── data_pipeline_excel/            # Pipeline per a dades Excel
        │   └── ingest_excel_rols.py
        ├── data_pipeline_scraping/         # Pipeline de scraping web (BRZ→SLV→GLD)
        │   ├── BRZ-Scraping.py
        │   ├── BRZ-SLV-Scraping.py
        │   └── SLV-GLD-Scraping.py
        └── utils/
            └── utils.py                    # Utilitats compartides (~1900 línies)
```

## Pipelines de dades

S'utilitza una arquitectura **medallion** (Bronze → Silver → Gold):

| Pipeline | Font | Descripció |
|----------|------|------------|
| **Documents PDF** | Fitxers PDF al volum UC | Parsing, chunking i indexació a Vector Search |
| **Web Scraping** | Pàgines web | Extracció, transformació i indexació |
| **Excel** | `rols-qualitat.xlsx` | Transformació directa a taula Delta + Vector Search |

## Configuració

### Variables a configurar a `databricks.yml`

Les següents variables requereixen valors reals abans del desplegament:

| Variable | Descripció |
|----------|------------|
| `schema_brz` | Esquema Bronze (reemplaçar `replace_schema_name_brz`) |
| `schema_slv` | Esquema Silver (reemplaçar `replace_schema_name_slv`) |
| `schema_gld` | Esquema Gold (reemplaçar `replace_schema_name_gld`) |
| `embedding_model` | Endpoint del model d'embeddings (reemplaçar `replace_embedding_model_endpoint`) |
| `vector_search_endpoint` | Endpoint de Vector Search (reemplaçar `replace_vector_search_endpoint`) |
| `catalog` | Catàleg de Unity Catalog (configurat per entorn a `targets`) |

### Mecanisme de plantilles

Els fitxers `plantilla_agent.py` i `plantilla_tools.py` contenen placeholders que es reemplacen en temps de build:

| Placeholder | Descripció |
|-------------|------------|
| `plantilla_variable_llm_endpoint_name` | Nom de l'endpoint del LLM |
| `plantilla_variable_lakebase_instance_name` | Nom de la instància Lakebase |
| `plantilla_variable_tool_rag_index_name_01` | Nom de l'índex de Vector Search |

## Desplegament

```bash
# Validar la configuració
databricks bundle validate

# Desplegar a l'entorn dev
databricks bundle deploy -t dev

# Executar un job específic
databricks bundle run job_create_agent -t dev
```

## Avaluació

L'agent s'avalua amb 3 scorers personalitzats en català:

1. **Utilitat**: La resposta ajuda a identificar l'expert adequat?
2. **To professional**: Resposta adequada per a context d'administració pública?
3. **Correcció**: La informació sobre els experts és factual?
