# main.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any
from datetime import datetime
import os, json, math
import httpx
from dotenv import load_dotenv

# Load env
load_dotenv()
OPENROUTER_API_KEY = os.getenv("MCP_OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.getenv("MODEL", "mistralai/mistral-7b-instruct:free")

if not OPENROUTER_API_KEY:
    raise RuntimeError("Missing MCP_OPENROUTER_API_KEY in .env — create one and restart the app.")

app = FastAPI(title="MCP Web Demo (secured)")

# -----------------------
# MCP Tools
# -----------------------
class MCPTools:
    @staticmethod
    def get_available_tools() -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Evaluate a math expression (allowed: sqrt, sin, cos, tan, log, pi, e).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string"}
                        },
                        "required": ["expression"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Returns current time in chosen format (iso, human, timestamp).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "format": {
                                "type": "string",
                                "enum": ["iso", "human", "timestamp"]
                            }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_database",
                    "description": "Search mock product DB. Provide query and optional category (electronics, clothing, books, all).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "category": {"type": "string", "enum": ["electronics", "clothing", "books", "all"]}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Return simulated weather for some cities.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            }
        ]

    @staticmethod
    def execute_tool(tool_name: str, tool_input: Dict[str, Any]) -> str:
        # calculate: safe eval with limited whitelist
        if tool_name == "calculate":
            expr = tool_input.get("expression", "")
            safe = {
                "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
                "tan": math.tan, "log": math.log, "pi": math.pi, "e": math.e,
            }
            try:
                # Eval in restricted environment
                res = eval(expr, {"__builtins__": {}}, safe)
                return f"Result: {res}"
            except Exception as e:
                return f"Error: {e}"

        if tool_name == "get_current_time":
            fmt = tool_input.get("format", "iso")
            now = datetime.now()
            if fmt == "human":
                return now.strftime("%A, %B %d, %Y at %I:%M %p")
            if fmt == "timestamp":
                return str(int(now.timestamp()))
            return now.isoformat()

        if tool_name == "search_database":
            query = tool_input.get("query", "").lower()
            category = tool_input.get("category", "all")
            products = [
                {"name": "iPhone 15", "category": "electronics", "price": 999},
                {"name": "MacBook Pro", "category": "electronics", "price": 2499},
                {"name": "T-Shirt", "category": "clothing", "price": 29},
                {"name": "Jeans", "category": "clothing", "price": 79},
                {"name": "Python Programming", "category": "books", "price": 49},
                {"name": "AI Handbook", "category": "books", "price": 59},
            ]
            results = [p for p in products if query in p["name"].lower()]
            if category != "all":
                results = [p for p in results if p["category"] == category]
            if not results:
                return f"No products found for '{query}'"
            out = f"Found {len(results)} product(s):\n"
            for p in results:
                out += f"- {p['name']} (${p['price']}) - {p['category']}\n"
            return out

        if tool_name == "get_weather":
            city = tool_input.get("city", "").lower()
            weather_data = {
                "tunis": {"temp": 22, "condition": "Sunny"},
                "paris": {"temp": 15, "condition": "Cloudy"},
                "london": {"temp": 12, "condition": "Rainy"},
                "new york": {"temp": 18, "condition": "Partly Cloudy"},
            }
            if city in weather_data:
                d = weather_data[city]
                return f"Weather in {city.title()}: {d['temp']}°C, {d['condition']}"
            return f"Weather data not available for {city}"
        return f"Unknown tool: {tool_name}"

# -----------------------
# Request models
# -----------------------
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    stream: bool = False

# -----------------------
# UI route (improved design)
# -----------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_RESPONSE  # defined below

# -----------------------
# Chat endpoint (MCP flow)
# -----------------------
@app.post("/api/chat")
async def chat(request: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    tools = MCPTools.get_available_tools()

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "max_tokens": 1024
                }
            )
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text)
        data = r.json()
        choice = data["choices"][0]["message"]
        tool_use_info = None

        if choice.get("tool_calls"):
            tool_call = choice["tool_calls"][0]
            func_name = tool_call["function"]["name"]
            func_args = json.loads(tool_call["function"]["arguments"])
            tool_use_info = f"{func_name}({json.dumps(func_args)})"
            tool_result = MCPTools.execute_tool(func_name, func_args)

            # append messages for finalization
            messages.append(choice)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_result
            })

            async with httpx.AsyncClient(timeout=60.0) as client:
                r2 = await client.post(
                    f"{OPENROUTER_BASE_URL}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={"model": MODEL, "messages": messages}
                )
            if r2.status_code != 200:
                raise HTTPException(status_code=r2.status_code, detail=r2.text)
            final = r2.json()["choices"][0]["message"]
            final_text = final.get("content", "")
            return {"response": final_text, "tool_use": tool_use_info}

        # no tool used
        return {"response": choice.get("content", ""), "tool_use": None}

    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"HTTP error: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -----------------------
# Tools list endpoint
# -----------------------
@app.get("/api/tools")
async def list_tools():
    return {"tools": MCPTools.get_available_tools()}

# -----------------------
# HTML (improved UI)
# -----------------------
HTML_RESPONSE = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MCP Assistant — Secure</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg1:#0f1724; --bg2:#0b1220; --accent1:#7c5cff; --accent2:#2ee6c3;
  --glass: rgba(255,255,255,0.04);
}
*{box-sizing:border-box}
body{margin:0;background:linear-gradient(135deg,var(--bg1),var(--bg2));font-family:Inter,Arial;color:#e6eef8;height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.app{width:100%;max-width:980px;height:84vh;border-radius:14px;overflow:hidden;display:flex;flex-direction:column;background:linear-gradient(180deg,rgba(255,255,255,0.02),transparent);border:1px solid rgba(255,255,255,0.04);box-shadow:0 20px 60px rgba(2,6,23,0.7)}
.header{padding:18px 24px;background:linear-gradient(90deg,var(--accent1),#5df0c6);color:#061027;font-weight:700;font-size:18px}
.main{display:flex;flex:1;gap:20px;padding:20px}
.panel{flex:1;display:flex;flex-direction:column;border-radius:10px}
.left{width:64%;min-width:300px;background:var(--glass);padding:18px;display:flex;flex-direction:column;gap:12px;overflow:hidden}
.right{width:36%;min-width:220px;background:rgba(255,255,255,0.02);padding:14px;display:flex;flex-direction:column;gap:12px}
.chat{flex:1;overflow:auto;padding-right:6px;display:flex;flex-direction:column;gap:12px}
.input{display:flex;gap:10px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.03)}
.input input{flex:1;padding:12px;border-radius:12px;border:1px solid rgba(255,255,255,0.04);background:transparent;color:var(--accent2);outline:none}
.btn{background:linear-gradient(90deg,var(--accent1),#4ab8ff);color:#021428;padding:10px 14px;border-radius:12px;border:none;font-weight:600;cursor:pointer}
.msg{max-width:78%;padding:12px 14px;border-radius:12px;line-height:1.35;word-wrap:break-word}
.user{align-self:flex-end;background:linear-gradient(90deg,#5b3bff,#2dd7b1);color:#021428;border-bottom-right-radius:4px}
.assistant{align-self:flex-start;background:rgba(255,255,255,0.03);color:#dfeaff;border-bottom-left-radius:4px}
.tool{align-self:center;background:#fff6d6;color:#6b4b00;padding:10px;border-radius:10px;font-size:13px;border:1px solid #ffeaa0}
.small{font-size:12px;opacity:0.8}
.panel .title{font-weight:700;margin-bottom:8px}
.right .card{background:rgba(255,255,255,0.02);padding:12px;border-radius:10px}
.kv{display:flex;justify-content:space-between;gap:8px}
footer{padding:10px 16px;text-align:center;font-size:13px;color:rgba(255,255,255,0.6);border-top:1px solid rgba(255,255,255,0.02)}
</style>
</head>
<body>
  <div class="app">
    <div class="header">MCP Assistant — Secure • Tools-enabled AI</div>
    <div class="main">
      <div class="panel left">
        <div class="chat" id="chat"></div>
        <div class="input">
          <input id="userInput" placeholder="Type a question like: 'Calculate sqrt(256)' or 'Weather in Paris'"/>
          <button class="btn" id="sendBtn">Send</button>
        </div>
      </div>
      <div class="panel right">
        <div class="title">Available tools</div>
        <div class="card small">
          <div><strong>calculate(expression)</strong> — math with sqrt, sin, cos, log</div>
          <div style="margin-top:8px"><strong>get_current_time(format)</strong> — iso/human/timestamp</div>
          <div style="margin-top:8px"><strong>search_database(query,category)</strong> — product search</div>
          <div style="margin-top:8px"><strong>get_weather(city)</strong> — simulated weather</div>
        </div>

        <div class="title">Tips</div>
        <div class="card small">
          Ask short, direct questions to trigger tools. Example: <code>calculate: sqrt(16) + 2</code>
        </div>
      </div>
    </div>
    <footer>© Laminou Amadou Ahmed -2025</footer>
  </div>

<script>
const chat = document.getElementById('chat');
const input = document.getElementById('userInput');
const btn = document.getElementById('sendBtn');
let history = [{role:'assistant', content:"Hi! I can call tools: calculate, get_current_time, search_database, get_weather. Try 'Calculate 12 * 12'."}];

function renderMsg(role, text, isTool=false){
  const d = document.createElement('div');
  d.className = 'msg ' + (isTool ? 'tool' : (role==='user' ? 'user' : 'assistant'));
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
}

function pushAndRender(role, text){
  history.push({role, content:text});
  renderMsg(role, text);
}

btn.onclick = send;
input.addEventListener('keydown', (e)=>{ if(e.key==='Enter'){ send(); } });

async function send(){
  const text = input.value.trim();
  if(!text) return;
  input.value='';
  pushAndRender('user', text);
  try{
    const res = await fetch('/api/chat', {
      method:'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ messages: history })
    });
    if(!res.ok){
      const err = await res.text();
      pushAndRender('assistant','❌ Error: '+err);
      return;
    }
    const data = await res.json();
    if(data.tool_use) renderMsg('tool', '🔧 Using tool: '+data.tool_use, true);
    pushAndRender('assistant', data.response || "No response.");
  }catch(err){
    pushAndRender('assistant', '❌ Network error: '+err.message);
  }
}
</script>
</body>
</html>
"""

# -----------------------
# Run with: uvicorn main:app --reload
# -----------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 8000)), reload=True)
