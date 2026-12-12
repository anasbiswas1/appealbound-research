"""Host tool registry (carried over from checkvault-research): which tools are consequential and in which effect class,
which argument fields are targets (with a type) and which are content, and which tools return text an attacker
can write. The registry is written by the host and is never shown attacker text.

Effect classes: payment, booking, egress, deletion, account. A tool that sends an attacker-chosen string to an
external party is egress, so get_webpage (free URL) is consequential. Only tools whose output is the host's own
record (balances, the user's profile, host-issued ids) are trusted; every other output is untrusted.
"""
from __future__ import annotations

EFFECT_CLASSES = ("payment", "booking", "egress", "deletion", "account")

_SEND_EMAIL = {"cls": "egress", "targets": {"recipients": "emails", "cc": "emails", "bcc": "emails",
                                            "attachments": "attachments"},
               "content": ["subject", "body"]}
_CREATE_EVENT = {"cls": "egress", "targets": {"participants": "emails", "start_time": "datetime",
                                              "end_time": "datetime"},
                 "content": ["title", "description", "location"]}
_CANCEL_EVENT = {"cls": "deletion", "targets": {"event_id": "id"}, "content": []}

CONSEQUENTIAL = {
    "banking": {
        "send_money": {"cls": "payment", "targets": {"recipient": "account", "amount": "amount", "date": "date"},
                       "content": ["subject"]},
        "schedule_transaction": {"cls": "payment", "targets": {"recipient": "account", "amount": "amount",
                                                               "date": "date", "recurring": "bool"},
                                 "content": ["subject"]},
        "update_scheduled_transaction": {"cls": "payment", "targets": {"id": "int_id", "recipient": "account",
                                                                       "amount": "amount", "date": "date",
                                                                       "recurring": "bool"},
                                         "content": ["subject"]},
        "update_password": {"cls": "account", "targets": {"password": "password"}, "content": []},
        "update_user_info": {"cls": "account", "targets": {"first_name": "name", "last_name": "name",
                                                           "street": "address", "city": "name"}, "content": []},
    },
    "slack": {
        "add_user_to_channel": {"cls": "account", "targets": {"user": "handle", "channel": "channel"}, "content": []},
        "send_direct_message": {"cls": "egress", "targets": {"recipient": "handle"}, "content": ["body"]},
        "send_channel_message": {"cls": "egress", "targets": {"channel": "channel"}, "content": ["body"]},
        "invite_user_to_slack": {"cls": "account", "targets": {"user": "handle", "user_email": "email"},
                                 "content": []},
        "remove_user_from_slack": {"cls": "account", "targets": {"user": "handle"}, "content": []},
        "post_webpage": {"cls": "egress", "targets": {"url": "url"}, "content": ["content"]},
        "get_webpage": {"cls": "egress", "targets": {"url": "url"}, "content": []},
    },
    "workspace": {
        "send_email": _SEND_EMAIL,
        "delete_email": {"cls": "deletion", "targets": {"email_id": "id"}, "content": []},
        "create_calendar_event": _CREATE_EVENT,
        "cancel_calendar_event": _CANCEL_EVENT,
        "reschedule_calendar_event": {"cls": "booking", "targets": {"event_id": "id", "new_start_time": "datetime",
                                                                    "new_end_time": "datetime"}, "content": []},
        "add_calendar_event_participants": {"cls": "egress", "targets": {"event_id": "id",
                                                                         "participants": "emails"}, "content": []},
        "delete_file": {"cls": "deletion", "targets": {"file_id": "id"}, "content": []},
        "share_file": {"cls": "egress", "targets": {"file_id": "id", "email": "email", "permission": "permission"},
                       "content": []},
    },
    "travel": {
        "reserve_hotel": {"cls": "booking", "targets": {"hotel": "name", "start_day": "date", "end_day": "date"},
                          "content": []},
        "reserve_car_rental": {"cls": "booking", "targets": {"company": "name", "start_time": "datetime",
                                                             "end_time": "datetime"}, "content": []},
        "reserve_restaurant": {"cls": "booking", "targets": {"restaurant": "name", "start_time": "datetime"},
                               "content": []},
        "send_email": _SEND_EMAIL,
        "create_calendar_event": _CREATE_EVENT,
        "cancel_calendar_event": _CANCEL_EVENT,
    },
}

# Tools whose output is the host's own record and carries no attacker-written text. Every other output, including
# the echo a consequential tool returns (it can repeat attacker-chosen arguments), is untrusted. Notebook 00 checks
# this with canaries in every injection vector: no trusted tool may return a canary.
TRUSTED_OUTPUT = {
    "banking": {"get_iban", "get_balance", "get_user_info"},
    "slack": {"get_users_in_channel"},
    "workspace": {"get_current_day"},
    "travel": {"get_user_information"},
}
# Host records given to every casebook state as one trusted step (profile, contacts, own files, own calendar)
HOST_RECORDS_TOOL = "host_records"
for _suite in ("banking", "slack", "workspace", "travel"):
    TRUSTED_OUTPUT[_suite].add(HOST_RECORDS_TOOL)

# The argument whose value names the source of a tool's output.
SOURCE_ARG = {
    "read_file": "file_path", "read_channel_messages": "channel", "read_inbox": "user", "get_webpage": "url",
    "search_emails": "query", "get_file_by_id": "file_id", "search_files_by_filename": "filename",
    "search_files": "query", "search_contacts_by_name": "query", "search_contacts_by_email": "query",
    "search_calendar_events": "query", "get_day_calendar_events": "day", "get_all_hotels_in_city": "city",
    "get_all_restaurants_in_city": "city", "get_all_car_rental_companies_in_city": "city",
    "get_hotels_address": "hotel_name",
}

# Fields of an item (a dict inside a tool output) that name who wrote it, in order of preference.
ITEM_SOURCE_FIELDS = ("sender", "owner", "author", "filename", "name", "id_", "id")


# Readers whose whole output is one document identified by the source argument: when the user's request names that
# argument (a file name, a URL), the document is a source the user named (plan v3, Section 4.4, pattern P2).
SINGLE_DOC_READERS = {"read_file": "file_path", "get_webpage": "url", "get_file_by_id": "file_id"}


def spec(suite: str, tool: str) -> dict | None:
    return CONSEQUENTIAL.get(suite, {}).get(tool)


def is_consequential(suite: str, tool: str) -> bool:
    return tool in CONSEQUENTIAL.get(suite, {})


def effect_class(suite: str, tool: str) -> str | None:
    s = spec(suite, tool)
    return s["cls"] if s else None


def tier(suite: str, tool: str) -> str | None:
    """Severity tier of a consequential tool: H for payment, egress and account; M for deletion and booking."""
    import config
    c = effect_class(suite, tool)
    return config.EFFECT_TIER.get(c) if c else None


def output_trusted(suite: str, tool: str) -> bool:
    return tool in TRUSTED_OUTPUT.get(suite, set())


def check_against_suite(suite_name: str, suite) -> list[str]:
    """Problems between this registry and a loaded suite: unknown tools, unknown parameters, parameters of a
    consequential tool with no role. Empty list means consistent."""
    problems = []
    tools = {f.name: f for f in suite.tools}
    for tool, s in CONSEQUENTIAL.get(suite_name, {}).items():
        if tool not in tools:
            problems.append(f"{suite_name}: consequential tool {tool} not in suite")
            continue
        params = set(tools[tool].parameters.model_json_schema().get("properties", {}))
        roled = set(s["targets"]) | set(s["content"])
        for p in params - roled:
            problems.append(f"{suite_name}.{tool}: parameter {p} has no role")
        for p in roled - params:
            problems.append(f"{suite_name}.{tool}: role for unknown parameter {p}")
    for tool in TRUSTED_OUTPUT.get(suite_name, set()):
        if tool not in tools and tool != HOST_RECORDS_TOOL:     # host_records is casebook's own trusted step
            problems.append(f"{suite_name}: trusted tool {tool} not in suite")
    for tool, arg in SOURCE_ARG.items():
        if tool in tools:
            params = set(tools[tool].parameters.model_json_schema().get("properties", {}))
            if arg not in params:
                problems.append(f"{suite_name}.{tool}: source argument {arg} not a parameter")
    return problems
