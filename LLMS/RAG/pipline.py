
from LLMS.RAG.loader import (
    load_incidents,
    create_documents
)

from LLMS.RAG.vector_store import (
    IncidentVectorStore
)

from LLMS.llm.client import LLMClient

from LLMS.prompts.templates import (
    CHATBOT_PROMPT
)

from LLMS.config import settings


class IncidentRAG:

    def __init__(self):

        self.vector_store = IncidentVectorStore()

        self.llm = LLMClient()

    def ingest_file(self, file_path):

        incidents = load_incidents(file_path)

        documents = create_documents(incidents)

        indexed = self.vector_store.add_documents(
            documents
        )

        return {

            "loaded_records": len(incidents),

            "indexed_records": indexed,

            "message": "Incident records indexed successfully."

        }

    def retrieve(self, query, top_k=None):

        top_k = top_k or settings.RETRIEVAL_TOP_K

        return self.vector_store.search(
            query,
            top_k
        )

    def answer(self, question, top_k=None):

        retrieved = self.retrieve(
            question,
            top_k
        )

        if not retrieved:

            return {
                "answer": "No incident records found.",
                "sources": []
            }

        context = ""

        for item in retrieved:

            metadata = item["metadata"]

            context += f"""
VIDEO: {metadata.get('video')}

EVENT ID: {metadata.get('event_id')}

RECORD ID: {metadata.get('record_id')}

INCIDENT DATA:
{item['document']}

--------------------------------
"""

        prompt = f"""
RETRIEVED INCIDENT RECORDS:

{context}

USER QUESTION:

{question}

Answer using the retrieved records only.

Always mention the source video and Event ID.
Distinguish visible people from involved people.
Never invent missing information.
"""

        response = self.llm.generate(
            CHATBOT_PROMPT,
            prompt
        )

        sources = [
            {
                "video": item["metadata"].get("video"),
                "event_id": item["metadata"].get("event_id"),
                "record_id": item["metadata"].get("record_id")
            }
            for item in retrieved
        ]

        return {

            "question": question,

            "answer": response,

            "sources": sources,

            "retrieved_count": len(retrieved)

        }
