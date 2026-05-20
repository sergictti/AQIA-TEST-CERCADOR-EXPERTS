
from databricks_langchain import (
    ChatDatabricks,
    UCFunctionToolkit,
    VectorSearchRetrieverTool,
)

from databricks.vector_search.reranker import DatabricksReranker
from datetime import datetime, date
from langchain.tools import tool


tools = []

# ==========================================================
# Eina de cerca d'experts (CTTI) - Vector Search amb Reranker
# ==========================================================

vector_search_tools = [
    VectorSearchRetrieverTool(
        index_name="dts_ctti_pre.rag_cercador_experts.experts_index",
        num_results=5,
        query_type="HYBRID",
        reranker=DatabricksReranker(
            columns_to_rerank=[
                "section",
                "page_title",
                "content_chunked",
            ]
        ),
        tool_name="Cercador_Experts",
        tool_description=(
            "Utilitza aquesta eina per cercar experts del CTTI. "
            "Pots cercar per nom, rol, habilitats tecniques, projectes "
            "o ambit de treball. Retorna informacio sobre els experts: "
            "nom, rol, habilitats, descripcio i contacte. "
            "IMPORTANT: El camp 'doc_uri' de cada resultat conte el CORREU ELECTRONIC de l'expert. "
            "Extreu-lo SEMPRE i inclou-lo a la resposta com a camp Contacte."
        ),
        columns=[
            "content_chunked",
            "doc_uri",
            "page_title",
            "section"
        ]
    )
]

@tool
def get_current_date() -> str:
    """
    Retorna la data actual en format ISO (AAAA-MM-DD).
    """
    return datetime.now().date().isoformat()


tools.extend([get_current_date])
tools.extend(vector_search_tools)
