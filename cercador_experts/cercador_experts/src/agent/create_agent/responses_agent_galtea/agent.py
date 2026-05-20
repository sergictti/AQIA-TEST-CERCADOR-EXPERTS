
import json
import logging
import os
import time
from typing import Annotated, Any, Generator, Optional, Sequence, TypedDict

from databricks.sdk import WorkspaceClient
import mlflow
from databricks_langchain import ChatDatabricks

from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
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

LLM_ENDPOINT_NAME = "databricks-gpt-oss-120b"

llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)

####################################
# Helpers: reasoning extraction & stripping
####################################

def _parse_content_blocks(content):
    blocks = None
    if isinstance(content, str) and content.strip().startswith("["):
        try:
            blocks = json.loads(content)
        except (ValueError, TypeError):
            return None, content
    elif isinstance(content, list):
        blocks = content

    if not isinstance(blocks, list):
        return None, content

    reasoning_parts = []
    text_parts = []

    for b in blocks:
        if not isinstance(b, dict):
            continue
        block_type = b.get("type", "")
        if block_type == "reasoning":
            summary = b.get("summary", [])
            for s in summary:
                if isinstance(s, dict) and s.get("type") == "summary_text":
                    reasoning_parts.append(s.get("text", ""))
        elif block_type == "text":
            text_parts.append(b.get("text", ""))

    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    clean_text = "\n".join(text_parts) if text_parts else content
    return reasoning, clean_text


def _strip_reasoning(content):
    _, clean = _parse_content_blocks(content)
    return clean


def _extract_reasoning(content):
    reasoning, _ = _parse_content_blocks(content)
    return reasoning


####################################
# Simple tool executor
####################################

def _invoke_tools(tools_list, state):
    """Execute tool calls from the last AI message and return ToolMessages."""
    last_message = state["messages"][-1]
    tool_map = {t.name: t for t in tools_list}
    results = []
    for tc in last_message.tool_calls:
        tool_name = tc["name"]
        tool_call_id = tc["id"]
        tool = tool_map.get(tool_name)
        if tool:
            try:
                output = tool.invoke(tc["args"])
            except Exception as e:
                output = "Error: " + str(e)
        else:
            output = "Tool not found: " + tool_name
        results.append(ToolMessage(content=str(output), tool_call_id=tool_call_id, name=tool_name))
    return {"messages": results}


####################################
# Agent state
####################################

class AgentState(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]


####################################
# Galtea-compatible Agent
#
# OUTPUT (consistent positions):
#   With tools:    output[0]=message, output[1]=function_call_output
#   Without tools: output[0]=message
#
# Galtea mappings:
#   output:            $.output[0].content[0].text
#   retrieval_context: $.output[1].output
####################################

class LangGraphResponsesAgent(ResponsesAgent):

    def __init__(self, llm, system_prompt, tools):
        self.workspace_client = WorkspaceClient()
        self.model = llm
        self.system_prompt = system_prompt
        self.tools = tools
        self.model_with_tools = self.model.bind_tools(tools) if tools else self.model
        self.graph = self._create_graph()

    def _create_graph(self):
        def should_continue(state):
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

        def call_model(state, config):
            response = model_runnable.invoke(state, config)
            raw_content = response.content
            reasoning = _extract_reasoning(raw_content)
            clean_text = _strip_reasoning(raw_content)

            if reasoning:
                try:
                    span = mlflow.get_current_active_span()
                    if span:
                        span.set_attributes({
                            "galtea.reasoning": reasoning,
                            "galtea.has_reasoning": True,
                        })
                except Exception:
                    pass

            if clean_text != raw_content:
                response = AIMessage(
                    content=clean_text,
                    tool_calls=response.tool_calls if hasattr(response, "tool_calls") else [],
                    id=response.id,
                )
            return {"messages": [response]}

        def call_tools(state, config):
            result = _invoke_tools(self.tools, state)
            try:
                span = mlflow.get_current_active_span()
                if span and result.get("messages"):
                    for msg in result["messages"]:
                        content = msg.content if hasattr(msg, "content") else str(msg)
                        doc_count = content.count("Document(") if isinstance(content, str) else 0
                        tool_name = msg.name if hasattr(msg, "name") else "unknown"
                        span.set_attributes({
                            "galtea.retrieval.doc_count": doc_count,
                            "galtea.retrieval.tool_name": tool_name,
                            "galtea.step": "vector_search_rag",
                        })
            except Exception:
                pass
            return result

        workflow = StateGraph(AgentState)
        workflow.add_node("agent", RunnableLambda(call_model))

        if self.tools:
            workflow.add_node("tools", RunnableLambda(call_tools))
            workflow.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
            workflow.add_edge("tools", "agent")
        else:
            workflow.add_edge("agent", END)

        workflow.set_entry_point("agent")
        return workflow.compile()

    def predict(self, request):
        """
        Galtea-compatible output (consistent positions):
          output[0] = message (ALWAYS) -> $.output[0].content[0].text
          output[1] = function_call_output (if RAG used) -> $.output[1].output
        """
        langchain_msgs = self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])
        input_state = {"messages": langchain_msgs}
        all_messages = []
        for event in self.graph.stream(input_state, stream_mode="updates"):
            for node_name, node_output in event.items():
                for msg in node_output.get("messages", []):
                    all_messages.append(msg)

        # Filter: final AIMessage (no tool_calls) + ToolMessages (retrieval)
        final_ai = None
        tool_msgs = []
        for msg in all_messages:
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                final_ai = msg
            elif isinstance(msg, ToolMessage):
                tool_msgs.append(msg)

        # Order: message FIRST, then retrieval context
        ordered = []
        if final_ai:
            ordered.append(final_ai)
        ordered.extend(tool_msgs)

        # Convert to Responses API items
        items = []
        for event in output_to_responses_items_stream(ordered):
            if event.type == "response.output_item.done":
                items.append(event.item)

        return ResponsesAgentResponse(output=items)

    def predict_stream(self, request):
        """Stream version - also filters to consistent output order."""
        langchain_msgs = self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])
        input_state = {"messages": langchain_msgs}
        all_messages = []
        for event in self.graph.stream(input_state, stream_mode="updates"):
            for node_name, node_output in event.items():
                for msg in node_output.get("messages", []):
                    all_messages.append(msg)

        # Same filtering: final AI message first, then ToolMessages
        final_ai = None
        tool_msgs = []
        for msg in all_messages:
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                final_ai = msg
            elif isinstance(msg, ToolMessage):
                tool_msgs.append(msg)

        ordered = []
        if final_ai:
            ordered.append(final_ai)
        ordered.extend(tool_msgs)

        yield from output_to_responses_items_stream(ordered)


# ----- Export model -----
mlflow.langchain.autolog()
AGENT = LangGraphResponsesAgent(llm, system_prompt, tools)
mlflow.models.set_model(AGENT)
