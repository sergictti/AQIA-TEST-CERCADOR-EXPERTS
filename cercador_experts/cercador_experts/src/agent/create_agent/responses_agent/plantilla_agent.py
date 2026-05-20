import json
import logging
import os
from typing import Annotated, Any, Generator, Optional, Sequence, TypedDict

from databricks.sdk import WorkspaceClient
import mlflow
from databricks_langchain import ChatDatabricks

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt.tool_node import ToolNode
from langchain_core.tools import BaseTool

from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
)

from tools import tools
from system_prompt import system_prompt

logger = logging.getLogger(__name__)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

####################################
# LLM
####################################

LLM_ENDPOINT_NAME = "plantilla_variable_llm_endpoint_name"

llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)

####################################
# Helper: strip reasoning blocks
####################################

def _strip_reasoning(content):
    """
    Strip reasoning blocks from model output, keeping only text content.
    The model (databricks-gpt-oss-120b) returns content as either:
      - A JSON string: '[{"type":"reasoning",...},{"type":"text","text":"..."}]'
      - A Python list of dicts: [{"type":"reasoning",...},{"type":"text","text":"..."}]
    Returns only the concatenated text portions.
    """
    if isinstance(content, str) and content.strip().startswith("["):
        try:
            blocks = json.loads(content)
            if isinstance(blocks, list):
                text_parts = [
                    b["text"] for b in blocks
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                if text_parts:
                    return "".join(text_parts)
        except (ValueError, KeyError, TypeError):
            pass
    elif isinstance(content, list):
        text_parts = [
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if text_parts:
            return "".join(text_parts)
    return content

####################################
# Agent state
####################################

class AgentState(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]
    custom_inputs: Optional[dict[str, Any]]
    custom_outputs: Optional[dict[str, Any]]

####################################
# Agent (sense memòria - Lakebase no disponible)
####################################

class LangGraphResponsesAgent(ResponsesAgent):

    def __init__(self, llm, system_prompt: str, tools: Optional[Sequence[BaseTool]]):
        self.workspace_client = WorkspaceClient()
        self.model = llm
        self.system_prompt = system_prompt
        self.tools = tools
        self.model_with_tools = self.model.bind_tools(tools) if tools else self.model
        self.graph = self._create_graph()

    def _create_graph(self):
        def should_continue(state: AgentState):
            last_message = state["messages"][-1]
            if isinstance(last_message, AIMessage) and last_message.tool_calls:
                return "continue"
            return "end"

        if self.system_prompt:
            preprocessor = RunnableLambda(
                lambda state: [{"role": "system", "content": self.system_prompt}] + state["messages"]
            )
        else:
            preprocessor = RunnableLambda(lambda state: state["messages"])

        model_runnable = preprocessor | self.model_with_tools

        def call_model(state: AgentState, config: RunnableConfig):
            response = model_runnable.invoke(state, config)
            # Strip reasoning blocks — playground only sees clean text
            # Full reasoning is still captured in MLflow traces via autolog
            clean = _strip_reasoning(response.content)
            if clean != response.content:
                response = AIMessage(
                    content=clean,
                    tool_calls=response.tool_calls if hasattr(response, 'tool_calls') else [],
                    id=response.id,
                )
            return {"messages": [response]}

        workflow = StateGraph(AgentState)
        workflow.add_node("agent", RunnableLambda(call_model))

        if self.tools:
            workflow.add_node("tools", ToolNode(self.tools))
            workflow.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
            workflow.add_edge("tools", "agent")
        else:
            workflow.add_edge("agent", END)

        workflow.set_entry_point("agent")
        return workflow.compile()

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        cc_msgs = self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])
        langchain_msgs = cc_msgs

        for event in self.graph.stream(
            {"messages": langchain_msgs},
            stream_mode=["updates", "messages"],
        ):
            if event[0] == "updates":
                for node_data in event[1].values():
                    if node_data.get("messages"):
                        yield from output_to_responses_items_stream(node_data["messages"])
            elif event[0] == "messages":
                try:
                    chunk = event[1][0]
                    if isinstance(chunk, AIMessageChunk) and chunk.content:
                        # Also strip reasoning from streaming chunks
                        clean_delta = _strip_reasoning(chunk.content)
                        if clean_delta:
                            yield ResponsesAgentStreamEvent(
                                **self.create_text_delta(delta=clean_delta, item_id=chunk.id),
                            )
                except Exception as exc:
                    logger.error("Error streaming chunk: %s", exc)


# ----- Export model -----
mlflow.langchain.autolog()
AGENT = LangGraphResponsesAgent(llm, system_prompt, tools)
mlflow.models.set_model(AGENT)
