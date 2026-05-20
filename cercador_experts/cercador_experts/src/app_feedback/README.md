# 📝 Agent Feedback API Documentation

This API allows external user interfaces (chatbots, dashboards, web apps) to log user feedback (sentiment and rationale) directly to Databricks MLflow Traces.

## 🚀 Connection Details

*   **Base URL**: `https://<YOUR-DATABRICKS-APP-URL>`
*   **Protocol**: HTTPS
*   **CORS**: Enabled globally (`Access-Control-Allow-Origin: *`). You can call this API from any browser frontend.

---

## 🔐 Authentication

Depending on your Databricks App configuration, you may need to authenticate.

1.  **Public/Open Apps**: No headers required.
2.  **Private Apps (External Access)**: Include a Databricks Personal Access Token (PAT) or Service Principal Token in the header.

```http
Authorization: Bearer dapi123456789...
```

---

## 📡 API Reference

### 1. Submit Feedback
Logs a "Thumbs Up" or "Thumbs Down" rating for a specific GenAI trace.

*   **Endpoint:** `/feedback`
*   **Method:** `POST`
*   **Content-Type:** `application/json`

#### Query Parameters (URL)
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `trace_id` | `string` | **Yes** | The unique MLflow Trace ID associated with the LLM generation. |
| `user_id` | `string` | No | Identifier for the user (e.g., email, username). Defaults to "anonymous". |

#### Request Body (JSON)
| Property | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `is_correct` | `boolean` | **Yes** | `true` for Positive (Thumbs Up) <br> `false` for Negative (Thumbs Down). |
| `comment` | `string` | No | Optional text explaining the reason for the rating. |

#### ✅ Success Response (200 OK)
```json
{
  "status": "success",
  "trace_id": "80b2203-9123-4567-89ab-cdef01234567"
}
```

#### ❌ Error Response (500 Server Error)
```json
{
  "detail": "Error logging feedback: [Error Message]"
}
```

---

### 2. Health Check
Verifies the API is running.

*   **Endpoint:** `/health`
*   **Method:** `GET`

#### Response
```json
{
  "status": "ready"
}
```

---

## 💻 Code Examples

### JavaScript / TypeScript (Fetch API)

Here is a ready-to-use TypeScript function for your frontend application.

```typescript
interface FeedbackPayload {
  is_correct: boolean; // true = positive, false = negative
  comment?: string;    // Optional rationale
}

/**
 * Logs user feedback to the Databricks API
 */
async function sendFeedback(traceId: string, feedback: FeedbackPayload, userId?: string) {
  
  // 1. Construct the URL with Query Params
  const baseUrl = "https://<YOUR-DATABRICKS-APP-URL>";
  const url = new URL(`${baseUrl}/feedback`);
  url.searchParams.append("trace_id", traceId);
  
  if (userId) {
    url.searchParams.append("user_id", userId);
  }

  // 2. Make the POST request
  try {
    const response = await fetch(url.toString(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        // Uncomment if Auth is required:
        // "Authorization": "Bearer <YOUR_TOKEN>" 
      },
      body: JSON.stringify(feedback),
    });

    if (!response.ok) {
      throw new Error(`API Error: ${response.statusText}`);
    }

    const data = await response.json();
    console.log("Feedback logged:", data);
    return data;

  } catch (error) {
    console.error("Failed to submit feedback:", error);
  }
}

// Usage Example
sendFeedback(
  "550e8400-e29b-41d4-a716-446655440000", 
  { is_correct: true, comment: "Great answer!" }, 
  "user_123"
);
```

### cURL (Command Line)

```bash
curl -X POST \
  "https://<YOUR-APP-URL>/feedback?trace_id=12345&user_id=test_user" \
  -H "Content-Type: application/json" \
  -d '{
    "is_correct": false,
    "comment": "The context was hallucinated."
  }'
```

---

## ⚠️ Common Pitfalls

1.  **Params vs Body**: Note that `trace_id` and `user_id` must be in the **Query String** (URL), while `is_correct` and `comment` must be in the **JSON Body**.
2.  **Boolean Values**: Ensure `is_correct` is a robust boolean (`true`/`false`), not a string ("true").
3.  **Trace ID**: The `trace_id` must match an existing Trace ID in your MLflow experiment to link the feedback correctly.