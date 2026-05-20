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
# Eina de cerca d'experts (CTTI)
# ==========================================================

vector_search_tools = [

    VectorSearchRetrieverTool(

        # Nom de l'índex en format 'catalog.schema.index'
        index_name="plantilla_variable_tool_rag_index_name_01",
        # NO MODIFICAR. Aquest valor es reemplaça automàticament
        # durant el desplegament quan s'executa create_agent.ipynb.

        # Nombre màxim de resultats a recuperar
        num_results=5,

        # Tipus de consulta per a la recuperació
        query_type="HYBRID",

        # Reranker per millorar l'ordenació dels resultats
        reranker=DatabricksReranker(
            columns_to_rerank=[
                "section",
                "page_title",
                "content_chunked",
            ]
        ),

        # Nom de l'eina que veurà el LLM
        tool_name="Cercador_Experts",

        # Descripció de l'eina per al LLM
        tool_description=(
            "Utilitza aquesta eina per cercar experts del CTTI. "
            "Pots cercar per nom, rol, habilitats tècniques, projectes "
            "o àmbit de treball. Retorna informació sobre els experts: "
            "nom, rol, habilitats, descripció i contacte."
        ),

        # Columnes retornades pel recuperador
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


tools.extend([
    get_current_date,
])

tools.extend(vector_search_tools)
