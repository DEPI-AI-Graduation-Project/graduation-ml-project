
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any

app = FastAPI(
    title="Fight Detection LLM Intelligence API",
    description="LLM-powered surveillance intelligence system",
    version="1.0.0"
)


class IncidentRequest(BaseModel):
    incident: Dict[str, Any]


class IngestRequest(BaseModel):
    file_path: str


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class IncidentQuestionRequest(BaseModel):
    incident: Dict[str, Any]
    question: str = Field(min_length=1, max_length=2000)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/api/info")
def api_info():

    return {
        "message": "Fight Detection LLM Intelligence API",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.post("/api/v1/incidents/summarize")
def summarize_incident(request: IncidentRequest):

    try:
        from LLMS.services.incident_service import (
            IncidentIntelligenceService
        )

        service = IncidentIntelligenceService()

        return service.summarize(request.incident)

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/api/v1/incidents/analyze")
def analyze_incident(request: IncidentRequest):

    try:
        from LLMS.services.incident_service import (
            IncidentIntelligenceService
        )

        service = IncidentIntelligenceService()

        return service.analyze(request.incident)

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/api/v1/incidents/ask")
def ask_about_incident(request: IncidentQuestionRequest):
    report = json.dumps(request.incident, ensure_ascii=False, default=str)
    if len(report) > 40000:
        raise HTTPException(
            status_code=413,
            detail="The selected video report is too large to send to the copilot.",
        )
    try:
        from LLMS.llm.client import LLMClient
        from LLMS.prompts.templates import BASE_PROMPT

        prompt = (
            "Answer the question using only the selected video's X3D analysis "
            "report below. This report contains metadata, not raw video frames. "
            "Do not claim to have watched the video or infer facts that are not "
            "in the report. If the report does not contain the answer, say so.\n\n"
            f"SELECTED VIDEO REPORT:\n{report}\n\n"
            f"QUESTION:\n{request.question}"
        )
        answer = LLMClient().generate(BASE_PROMPT, prompt)
        return {
            "video": request.incident.get("video_name", request.incident.get("Video")),
            "answer": answer,
        }
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/api/v1/ingest")
def ingest_incidents(request: IngestRequest):

    try:
        from LLMS.RAG.pipline import IncidentRAG

        rag = IncidentRAG()

        return rag.ingest_file(
            request.file_path
        )

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/api/v1/retrieve")
def retrieve_incidents(request: RetrieveRequest):

    try:
        from LLMS.RAG.pipline import IncidentRAG

        rag = IncidentRAG()

        results = rag.retrieve(
            request.query,
            request.top_k
        )

        return {
            "results": results,
            "count": len(results)
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/api/v1/chat")
def chat_with_surveillance_data(request: ChatRequest):

    try:
        from LLMS.RAG.pipline import IncidentRAG

        rag = IncidentRAG()

        return rag.answer(
            request.question,
            request.top_k
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
