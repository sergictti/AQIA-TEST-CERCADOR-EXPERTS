import os
import logging
import uuid
from typing import Optional
import uvicorn
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import mlflow
from mlflow.entities import AssessmentSource

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("feedback-app")

app = FastAPI()

# MLflow
mlflow.set_tracking_uri("databricks")

# -------------------------------------------------------------------------
# 1. DATA MODELS
# -------------------------------------------------------------------------
class FeedbackRequest(BaseModel):
    is_correct: bool
    comment: Optional[str] = None

# -------------------------------------------------------------------------
# 2. API ENDPOINTS (The Logic)
# -------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ready"}

@app.post("/feedback")
def submit_feedback(
    trace_id: str = Query(..., description="The trace ID"),
    feedback: FeedbackRequest = ...,
    user_id: Optional[str] = Query(None, description="User identifier")
):
    logger.info(f"Received feedback for trace_id: {trace_id}")
    try:
        mlflow.log_feedback(
            trace_id=trace_id,
            name="user_feedback",
            value=feedback.is_correct, 
            source=AssessmentSource(
                source_type="HUMAN",
                source_id=user_id if user_id else "anonymous"
            ),
            rationale=feedback.comment
        )
        return {"status": "success", "trace_id": trace_id}
    except Exception as e:
        logger.error(f"Error logging feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# -------------------------------------------------------------------------
# 3. UI ENDPOINT (The "Merged" Interface)
# -------------------------------------------------------------------------
# This serves the HTML page to test
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    # We generate a default Trace ID for the UI to use
    default_trace_id = str(uuid.uuid4())
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>🤖 Agent Feedback Tester</title>
        <!-- Use Tailwind CSS for nice styling (loaded from CDN) -->
        <script src="https://cdn.tailwindcss.com"></script>
        <style>
            body {{ background-color: #f8f9fa; }}
            .card {{ background: white; padding: 2rem; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        </style>
    </head>
    <body class="flex items-center justify-center min-h-screen">

        <div class="w-full max-w-2xl p-4">
            <h1 class="text-3xl font-bold text-gray-800 mb-6 text-center">🤖 Agent Feedback Tester</h1>

            <!-- SECTION 1: CONTEXT -->
            <div class="card mb-6">
                <h2 class="text-xl font-semibold mb-4 text-gray-700">1. Trace Context</h2>
                
                <div class="grid grid-cols-4 gap-4 mb-4">
                    <div class="col-span-3">
                        <label class="block text-sm font-medium text-gray-600">Trace ID</label>
                        <input type="text" id="trace_id" value="{default_trace_id}" 
                               class="mt-1 block w-full p-2 border rounded border-gray-300 focus:ring-blue-500 focus:border-blue-500">
                    </div>
                    <div class="flex items-end">
                        <button onclick="generateNewId()" 
                                class="w-full bg-gray-200 hover:bg-gray-300 text-gray-700 font-bold py-2 px-4 rounded">
                            🔄 New ID
                        </button>
                    </div>
                </div>

                <div class="mb-2">
                    <label class="block text-sm font-medium text-gray-600">User ID</label>
                    <input type="text" id="user_id" value="browser_tester_01" 
                           class="mt-1 block w-full p-2 border rounded border-gray-300 focus:ring-blue-500 focus:border-blue-500">
                </div>
            </div>

            <!-- SECTION 2: FEEDBACK -->
            <div class="card">
                <h2 class="text-xl font-semibold mb-4 text-gray-700">2. Rate the Response</h2>
                
                <div class="flex space-x-4 mb-6 justify-center">
                    <button id="btn-up" onclick="selectSentiment(true)" 
                            class="p-4 rounded-full border-2 border-gray-200 hover:bg-green-50 transition text-4xl grayscale hover:grayscale-0">
                        👍
                    </button>
                    <button id="btn-down" onclick="selectSentiment(false)" 
                            class="p-4 rounded-full border-2 border-gray-200 hover:bg-red-50 transition text-4xl grayscale hover:grayscale-0">
                        👎
                    </button>
                </div>

                <div class="mb-4">
                    <label class="block text-sm font-medium text-gray-600">Rationale (Optional)</label>
                    <textarea id="comment" rows="3" placeholder="Why was this helpful or unhelpful?"
                              class="mt-1 block w-full p-2 border rounded border-gray-300 focus:ring-blue-500 focus:border-blue-500"></textarea>
                </div>

                <button id="submit-btn" onclick="submitFeedback()" disabled
                        class="w-full bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 px-4 rounded disabled:opacity-50 disabled:cursor-not-allowed">
                    Submit Feedback
                </button>
                
                <div id="status-msg" class="mt-4 text-center hidden"></div>
                <div id="json-response" class="mt-4 bg-gray-900 text-green-400 p-4 rounded text-xs font-mono hidden overflow-auto"></div>
            </div>
        </div>

        <script>
            let selectedSentiment = null;

            function generateNewId() {{
                const newId = crypto.randomUUID();
                document.getElementById('trace_id').value = newId;
            }}

            function selectSentiment(isPositive) {{
                selectedSentiment = isPositive;
                
                // Visual update
                document.getElementById('btn-up').className = isPositive 
                    ? "p-4 rounded-full border-2 border-green-500 bg-green-100 text-4xl" 
                    : "p-4 rounded-full border-2 border-gray-200 hover:bg-green-50 text-4xl grayscale opacity-50";
                
                document.getElementById('btn-down').className = !isPositive 
                    ? "p-4 rounded-full border-2 border-red-500 bg-red-100 text-4xl" 
                    : "p-4 rounded-full border-2 border-gray-200 hover:bg-red-50 text-4xl grayscale opacity-50";
                
                document.getElementById('submit-btn').disabled = false;
            }}

            async function submitFeedback() {{
                const traceId = document.getElementById('trace_id').value;
                const userId = document.getElementById('user_id').value;
                const comment = document.getElementById('comment').value;
                const statusDiv = document.getElementById('status-msg');
                const jsonDiv = document.getElementById('json-response');
                const btn = document.getElementById('submit-btn');

                btn.innerText = "Sending...";
                btn.disabled = true;
                statusDiv.classList.add('hidden');
                jsonDiv.classList.add('hidden');

                const payload = {{
                    is_correct: selectedSentiment,
                    comment: comment
                }};

                try {{
                    // CALL THE INTERNAL API
                    const url = `/feedback?trace_id=${{traceId}}&user_id=${{userId}}`;
                    
                    const response = await fetch(url, {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify(payload)
                    }});
                    
                    const data = await response.json();

                    if (response.ok) {{
                        statusDiv.innerHTML = '✅ <span class="font-bold text-green-600">Feedback Logged Successfully!</span>';
                        jsonDiv.innerText = JSON.stringify(data, null, 2);
                        jsonDiv.classList.remove('hidden');
                    }} else {{
                        statusDiv.innerHTML = '❌ <span class="font-bold text-red-600">Error: ' + (data.detail || 'Unknown') + '</span>';
                    }}
                }} catch (error) {{
                    statusDiv.innerHTML = '⚠️ <span class="font-bold text-red-600">Connection Failed: ' + error + '</span>';
                }} finally {{
                    statusDiv.classList.remove('hidden');
                    btn.innerText = "Submit Feedback";
                    btn.disabled = false;
                }}
            }}
        </script>
    </body>
    </html>
    """
    return html_content

# -------------------------------------------------------------------------
# 4. ENTRY POINT
# -------------------------------------------------------------------------
if __name__ == "__main__":
    # Databricks automatically sets the 'PORT' environment variable
    port = int(os.getenv("PORT", 8000))
    print(f"Starting Merged App on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)