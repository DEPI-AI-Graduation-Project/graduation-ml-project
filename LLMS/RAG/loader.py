
import json
from pathlib import Path

import pandas as pd

from LLMS.schemas.incident import (
    normalize_incident,
    incident_to_text
)


def load_incidents(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    extension = path.suffix.lower()

    if extension == ".xlsx":

        df = pd.read_excel(path)

        data = df.to_dict(
            orient="records"
        )

    elif extension == ".csv":

        df = pd.read_csv(path)

        data = df.to_dict(
            orient="records"
        )

    elif extension == ".json":

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if isinstance(data, dict):
            data = data.get("incidents", [data])

    else:

        raise ValueError(
            "Only XLSX, CSV and JSON are supported."
        )

    incidents = []

    for row in data:

        incident = normalize_incident(row)

        incidents.append(incident)

    return incidents


def create_documents(incidents):

    documents = []

    for incident in incidents:

        documents.append({

            "id": incident["record_id"],

            "event_id": incident["event_id"],

            "video": incident["video"],

            "text": incident_to_text(incident),

            "metadata": {

                "record_id": incident["record_id"],

                "event_id": incident["event_id"],

                "video": incident["video"],

                "severity": str(
                    incident.get("severity") or "Unknown"
                ),

                "status": str(
                    incident.get("status") or "Unknown"
                ),

                "duration": str(
                    incident.get("duration") or "Unknown"
                )

            }

        })

    return documents
