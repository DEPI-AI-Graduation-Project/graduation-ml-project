
from LLMS.llm.client import LLMClient

from LLMS.prompts.templates import (
    SUMMARY_PROMPT,
    ANALYSIS_PROMPT
)

from LLMS.schemas.incident import (
    normalize_incident,
    incident_to_text
)


class IncidentIntelligenceService:

    def __init__(self):

        self.llm = LLMClient()

    def summarize(self, incident_data):

        incident = normalize_incident(incident_data)

        prompt = f"""
        Generate a summary for this incident.

        INCIDENT DATA:

        {incident_to_text(incident)}
        """

        result = self.llm.generate(
            SUMMARY_PROMPT,
            prompt
        )

        return {
            "event_id": incident["event_id"],
            "summary": result
        }

    def analyze(self, incident_data):

        incident = normalize_incident(incident_data)

        prompt = f"""
        Analyze the following surveillance incident.

        INCIDENT DATA:

        {incident_to_text(incident)}
        """

        result = self.llm.generate(
            ANALYSIS_PROMPT,
            prompt
        )

        return {
            "event_id": incident["event_id"],
            "analysis": result
        }
