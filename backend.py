"""
DocuGenius Backend API
A FastAPI server that integrates Claude AI for writing assistance

Endpoints:
- POST /fix - Fix grammar and spelling
- POST /rephrase - Rewrite text professionally
- POST /summarize - Extract key points
- POST /expand - Add detail and context
- POST /chat - Free-form AI conversation
- GET /health - Health check
- GET / - API information

Author: Rachana B S
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import anthropic
import os
import time

# ═══════════════════════════════════════════════════════════════════════════════
# FASTAPI APP INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="DocuGenius API",
    description="AI Writing Assistant Backend powered by Claude (Anthropic)",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: specify your Chrome extension ID
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Anthropic client
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class AIRequest(BaseModel):
    text: str
    action: str  # "fix" | "rephrase" | "summarize" | "expand"
    context: Optional[str] = None  # surrounding document context

class AIResponse(BaseModel):
    result: str
    action: str
    original_length: int
    result_length: int
    processing_time_ms: int

class ChatRequest(BaseModel):
    message: str
    document_context: Optional[str] = None
    history: Optional[list] = []

class ChatResponse(BaseModel):
    reply: str
    processing_time_ms: int

# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS FOR CLAUDE AI
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPTS = {
    "fix": """You are DocuGenius, an expert writing assistant integrated into Google Docs.
Your task is to fix grammar, spelling, punctuation, and clarity issues in the provided text.
Rules:
- Preserve the author's original meaning and voice
- Fix grammatical errors, awkward phrasing, and punctuation
- Improve sentence flow and readability
- Return ONLY the corrected text, no explanations or extra commentary
- Keep the same length and structure as the original""",

    "rephrase": """You are DocuGenius, an expert writing assistant integrated into Google Docs.
Your task is to rephrase the provided text to make it more professional, concise, and impactful.
Rules:
- Maintain the same core meaning and information
- Use stronger, more active voice
- Eliminate redundancy and wordiness
- Make it more engaging and professional
- Return ONLY the rephrased text, no explanations""",

    "summarize": """You are DocuGenius, an expert writing assistant integrated into Google Docs.
Your task is to summarize the provided text into key points.
Rules:
- Capture all essential information
- Use clear, concise language
- Structure as flowing prose unless bullet points are clearly better
- Keep the summary to 30-40% of the original length
- Return ONLY the summary, no introductory phrases like "Here is a summary:"
- Do not add commentary, just the summary itself""",

    "expand": """You are DocuGenius, an expert writing assistant integrated into Google Docs.
Your task is to expand the provided text with more detail, context, and supporting information.
Rules:
- Add meaningful content, not filler
- Maintain the original tone and style
- Include relevant examples, statistics concepts, or elaboration where appropriate
- Aim for 2-3x the original length
- Return ONLY the expanded text, no commentary"""
}

CHAT_SYSTEM = """You are DocuGenius, a friendly and expert AI writing assistant embedded in Google Docs.
You help users improve their documents through grammar fixes, rephrasing, summarization, and expansion.
You are concise, helpful, and professional. When given document context, refer to it naturally.
If asked to perform an action on text, remind the user to select the text and use the Quick Actions panel.
Keep responses under 100 words unless more detail is genuinely needed."""

# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    """API information and available endpoints"""
    return {
        "name": "DocuGenius API",
        "version": "2.1.0",
        "status": "running",
        "model": "claude-sonnet-4-20250514",
        "endpoints": ["/fix", "/rephrase", "/summarize", "/expand", "/chat", "/health"]
    }

@app.get("/health")
def health():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": time.time()}


@app.post("/fix", response_model=AIResponse)
async def fix_grammar(req: AIRequest):
    """Fix grammar, spelling, and punctuation errors in the text."""
    return await process_text(req, "fix")


@app.post("/rephrase", response_model=AIResponse)
async def rephrase_text(req: AIRequest):
    """Rephrase text to be more professional and concise."""
    return await process_text(req, "rephrase")


@app.post("/summarize", response_model=AIResponse)
async def summarize_text(req: AIRequest):
    """Summarize the provided text into key points."""
    return await process_text(req, "summarize")


@app.post("/expand", response_model=AIResponse)
async def expand_text(req: AIRequest):
    """Expand text with more detail and context."""
    return await process_text(req, "expand")


@app.post("/action", response_model=AIResponse)
async def generic_action(req: AIRequest):
    """Generic endpoint — specify action: fix | rephrase | summarize | expand"""
    if req.action not in SYSTEM_PROMPTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action '{req.action}'. Must be one of: fix, rephrase, summarize, expand"
        )
    return await process_text(req, req.action)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Free-form chat with DocuGenius about your document."""
    start = time.time()

    try:
        messages = []

        # Include conversation history
        for msg in (req.history or []):
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})

        # Build user message with optional doc context
        user_content = req.message
        if req.document_context:
            user_content = (
                f"[Document excerpt for context]:\n{req.document_context[:800]}\n\n"
                f"[User message]: {req.message}"
            )

        messages.append({"role": "user", "content": user_content})

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            system=CHAT_SYSTEM,
            messages=messages
        )

        reply = response.content[0].text
        ms = int((time.time() - start) * 1000)
        return ChatResponse(reply=reply, processing_time_ms=ms)

    except anthropic.APIError as e:
        raise HTTPException(status_code=502, detail=f"Anthropic API error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

async def process_text(req: AIRequest, action: str) -> AIResponse:
    """
    Process text with Claude AI based on the specified action.
    
    Args:
        req: AIRequest containing text and optional context
        action: One of "fix", "rephrase", "summarize", "expand"
    
    Returns:
        AIResponse with processed result and metadata
    """
    start = time.time()

    # Validation
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(req.text) > 8000:
        raise HTTPException(status_code=400, detail="Text too long. Maximum 8000 characters.")

    try:
        # Prepare user message
        user_msg = req.text
        if req.context:
            user_msg = f"[Document context for reference]:\n{req.context[:400]}\n\n[Text to process]:\n{req.text}"

        # Call Claude API
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=SYSTEM_PROMPTS[action],
            messages=[{"role": "user", "content": user_msg}]
        )

        result = response.content[0].text.strip()
        ms = int((time.time() - start) * 1000)

        return AIResponse(
            result=result,
            action=action,
            original_length=len(req.text),
            result_length=len(result),
            processing_time_ms=ms
        )

    except anthropic.APIError as e:
        raise HTTPException(status_code=502, detail=f"Anthropic API error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
# RUN SERVER
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting DocuGenius API Server...")
    print("📍 API will be available at: http://localhost:8000")
    print("📖 API Docs: http://localhost:8000/docs")
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
