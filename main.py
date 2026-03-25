"""
Prompt-chaining demo: research text -> summary -> student question.
Set OPENAI_API_KEY in the environment or in a .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Prompt chaining demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR)), name="assets")


class ChainRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Research-related input text")


class ChainResponse(BaseModel):
    summary: str
    question: str


def build_chain():
    """Two-step LCEL chain: text -> summary -> student question."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
        api_key=api_key,
    )

    summarize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You summarize academic and research-oriented text clearly for undergraduate "
                "readers. Preserve key findings, methods, and limitations when present. "
                "Use plain language and short paragraphs.",
            ),
            (
                "human",
                "Summarize the following text in 2–4 concise paragraphs:\n\n{text}",
            ),
        ]
    )

    question_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You write one realistic question a curious student would ask after reading "
                "a summary, to deepen understanding. Output only the question, no preamble.",
            ),
            (
                "human",
                "Summary:\n{summary}\n\nWhat is one question a student would most likely ask?",
            ),
        ]
    )

    summarize_chain = summarize_prompt | llm | StrOutputParser()
    question_chain = question_prompt | llm | StrOutputParser()

    return RunnablePassthrough.assign(summary=summarize_chain) | RunnablePassthrough.assign(
        question=question_chain
    )


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.post("/api/chain", response_model=ChainResponse)
async def run_chain(body: ChainRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")

    try:
        chain = build_chain()
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    try:
        out = await chain.ainvoke({"text": text})
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Model call failed: {e!s}",
        ) from e

    return ChainResponse(
        summary=str(out["summary"]).strip(),
        question=str(out["question"]).strip(),
    )
