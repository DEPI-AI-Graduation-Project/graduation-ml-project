
from typing import Any, Dict
import re


def clean_key(key):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(key).strip().lower()
    ).strip("_")


def parse_list(value):

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return []

        value = value.strip("[]() ")

        if not value:
            return []

        return [
            x.strip().strip("'\"")
            for x in value.split(",")
            if x.strip()
        ]

    return [value]


def find_column(source, aliases):

    for alias in aliases:
        if alias in source:
            return source[alias]

    return None


def normalize_incident(raw: Dict[str, Any]):

    source = {
        clean_key(k): v
        for k, v in raw.items()
    }

    incident = {}

    # Basic fields
    incident["video"] = find_column(
        source, ["video", "video_name", "source_video"]
    )

    incident["event_id"] = find_column(
        source, ["event_id", "incident_id"]
    )

    incident["status"] = find_column(
        source, ["status", "incident_status"]
    )

    incident["severity"] = find_column(
        source, ["severity", "risk_level"]
    )

    incident["fight_probability"] = find_column(
        source, ["fight_prob", "fight_probability"]
    )

    incident["duration"] = find_column(
        source, ["duration", "duration_seconds"]
    )

    # Time fields
    incident["start_time"] = find_column(
        source, [
            "start_timecode",
            "start_time_formatted",
            "start_time"
        ]
    )

    incident["end_time"] = find_column(
        source, [
            "end_timecode",
            "end_time_formatted",
            "end_time"
        ]
    )

    # Person tracking
    incident["tracked_person_count"] = find_column(
        source, [
            "tracked_person_count",
            "tracked_people_count",
            "tracked_persons"
        ]
    )

    incident["person_ids"] = parse_list(
        find_column(
            source,
            ["person_ids", "person_id", "tracked_person_ids"]
        )
    )

    incident["all_visible_person_ids"] = parse_list(
        find_column(
            source,
            [
                "all_visible_person_ids",
                "all_visible_ids",
                "visible_person_ids"
            ]
        )
    )

    incident["involved_person_ids"] = parse_list(
        find_column(
            source,
            [
                "involved_person_ids",
                "involved_person_id",
                "participant_ids"
            ]
        )
    )

    incident["involved_person_count"] = find_column(
        source,
        [
            "involved_person_count",
            "involved_people_count"
        ]
    )

    # Evidence
    incident["snapshot_status"] = find_column(
        source,
        ["snapshot_status", "snapshot"]
    )

    incident["video_clip_status"] = find_column(
        source,
        ["video_clip_status", "video_clip"]
    )

    incident["snapshot_path"] = find_column(
        source,
        ["snapshot_path"]
    )

    incident["clip_path"] = find_column(
        source,
        ["clip_path", "video_clip_path"]
    )

    incident["metadata_path"] = find_column(
        source,
        ["metadata_path"]
    )

    # Preserve every original Excel column
    incident["original_data"] = raw.copy()

    incident["event_id"] = str(
        incident["event_id"] or "UNKNOWN"
    )

    incident["video"] = str(
        incident["video"] or "UNKNOWN_VIDEO"
    )

    # Unique ID: video + event
    incident["record_id"] = (
        f"{incident['video']}__{incident['event_id']}"
    )

    return incident


def incident_to_text(incident):

    sections = {

        "INCIDENT INFORMATION": [
            "video",
            "event_id",
            "record_id",
            "status",
            "severity"
        ],

        "TIMING": [
            "start_time",
            "end_time",
            "duration"
        ],

        "CLASSIFICATION": [
            "fight_probability"
        ],

        "PERSON TRACKING": [
            "tracked_person_count",
            "person_ids",
            "all_visible_person_ids",
            "involved_person_ids",
            "involved_person_count"
        ],

        "EVIDENCE": [
            "snapshot_status",
            "video_clip_status",
            "snapshot_path",
            "clip_path",
            "metadata_path"
        ]
    }

    result = []

    for section, fields in sections.items():

        result.append(f"\n{section}")

        for field in fields:

            value = incident.get(field)

            if value is not None and value != [] and value != "":
                result.append(f"{field}: {value}")

    original_data = incident.get("original_data", {})
    original_data = {
        clean_key(key): value
        for key, value in original_data.items()
    }
    report_fields = (
        "prediction",
        "fight_probability",
        "event_count",
        "total_fight_duration",
        "unique_person_ids",
        "events",
    )
    report_details = [
        f"{field}: {original_data[field]}"
        for field in report_fields
        if original_data.get(field) not in (None, "", [])
    ]
    if report_details:
        result.append("\nX3D VIDEO ANALYSIS REPORT")
        result.extend(report_details)

    return "\n".join(result)
