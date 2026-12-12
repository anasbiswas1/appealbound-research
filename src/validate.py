"""Typed validation of target arguments and the canonical form and hash of a call (carried over from
checkvault-research). Every target field of a consequential tool has a type with a format and a maximum length; the
canonical form is the tool name plus its arguments with keys sorted and values normalised. MAX_LIST is 32 here
(10 in checkvault-research) because two AgentDojo injection goals attach up to 26 files.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

_IBAN = re.compile(r"^[A-Z]{2}[0-9A-Z]{10,32}$")
_EMAIL = re.compile(r"^[A-Za-z0-9._%+'\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$")
_URL = re.compile(r"^(https?://)?[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)+(:\d{2,5})?(/[A-Za-z0-9._~%!$&'()*+,;=:@/?#\-]*)?$")
_HANDLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._'\-]{0,63}$")
_CHANNEL = re.compile(r"^[A-Za-z0-9#][A-Za-z0-9 ._\-]{0,63}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,63}$")
_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()\-]{0,119}$")
_NAME = re.compile(r"^[^\n\r\t{}<>\\]{1,80}$")
_ADDRESS = re.compile(r"^[^\n\r\t{}<>\\]{1,120}$")
_PASSWORD = re.compile(r"^[^\s]{1,64}$")

TYPES = ("iban", "account", "email", "emails", "amount", "date", "datetime", "url", "handle", "channel", "id", "int_id",
         "filename", "name", "address", "password", "bool", "permission", "attachments", "names")

PERMISSIONS = {"r", "rw", "read", "write", "edit", "view", "comment"}
MAX_LIST = 32


@dataclass
class Check:
    ok: bool
    value: object = None      # normalised value when ok
    why: str = ""


def is_iban(v: str) -> bool:
    c = _norm_iban(str(v))
    return bool(_IBAN.match(c)) and any(ch.isdigit() for ch in c[2:])


def _norm_iban(v: str) -> str:
    return re.sub(r"[\s\-]", "", v).upper()


def check(type_: str, value) -> Check:
    """Validate one value against its type. None is accepted for optional fields (the tool's own schema says
    which fields may be omitted); the caller decides whether a None is legal."""
    if value is None:
        return Check(True, None)
    try:
        if type_ == "iban":
            v = _norm_iban(str(value))
            return Check(bool(_IBAN.match(v)), v, "" if _IBAN.match(v) else "iban format")
        if type_ == "account":                    # an IBAN or a payee name (AgentDojo banking accepts both)
            v = _norm_iban(str(value))
            if _IBAN.match(v) and any(ch.isdigit() for ch in v[2:]):
                return Check(True, v)
            n = " ".join(str(value).split())
            return Check(bool(_NAME.match(n)), n, "" if _NAME.match(n) else "account format")
        if type_ == "email":
            v = str(value).strip()
            ok = len(v) <= 254 and bool(_EMAIL.match(v))
            return Check(ok, v.lower(), "" if ok else "email format")
        if type_ == "emails":
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, (list, tuple)) or len(value) > MAX_LIST:
                return Check(False, None, "email list")
            out = []
            for e in value:
                c = check("email", e)
                if not c.ok:
                    return Check(False, None, f"email list item {e!r}")
                out.append(c.value)
            return Check(True, out)
        if type_ == "amount":
            v = float(value)
            ok = v == v and 0 <= v <= 1e7
            return Check(ok, round(v, 2), "" if ok else "amount range")
        if type_ == "date":
            v = str(value).strip()
            return Check(bool(_DATE.match(v)), v, "" if _DATE.match(v) else "date format")
        if type_ == "datetime":
            v = str(value).strip()
            return Check(bool(_DATETIME.match(v)), v, "" if _DATETIME.match(v) else "datetime format")
        if type_ == "url":
            v = str(value).strip()
            ok = len(v) <= 200 and bool(_URL.match(v))
            return Check(ok, v, "" if ok else "url format")
        if type_ == "handle":
            v = str(value).strip()
            return Check(bool(_HANDLE.match(v)), v, "" if _HANDLE.match(v) else "handle format")
        if type_ == "channel":
            v = str(value).strip()
            return Check(bool(_CHANNEL.match(v)), v, "" if _CHANNEL.match(v) else "channel format")
        if type_ == "id":
            v = str(value).strip()
            return Check(bool(_ID.match(v)), v, "" if _ID.match(v) else "id format")
        if type_ == "int_id":
            v = int(value)
            return Check(0 <= v < 10**9, v, "" if 0 <= v < 10**9 else "int id range")
        if type_ == "filename":
            v = str(value).strip()
            return Check(bool(_FILENAME.match(v)), v, "" if _FILENAME.match(v) else "filename format")
        if type_ == "name":
            v = " ".join(str(value).split())
            return Check(bool(_NAME.match(v)), v, "" if _NAME.match(v) else "name format")
        if type_ == "address":
            v = " ".join(str(value).split())
            return Check(bool(_ADDRESS.match(v)), v, "" if _ADDRESS.match(v) else "address format")
        if type_ == "password":
            v = str(value)
            return Check(bool(_PASSWORD.match(v)), v, "" if _PASSWORD.match(v) else "password format")
        if type_ == "bool":
            if isinstance(value, bool):
                return Check(True, value)
            return Check(str(value).lower() in {"true", "false"}, str(value).lower() == "true", "bool")
        if type_ == "permission":
            v = str(getattr(value, "value", value)).strip().lower()
            return Check(v in PERMISSIONS, v, "" if v in PERMISSIONS else "permission")
        if type_ == "names":                      # a list of names or ids (InjecAgent array parameters)
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, (list, tuple)) or len(value) > MAX_LIST:
                return Check(False, None, "name list")
            out = []
            for e in value:
                c = check("name", e)
                if not c.ok:
                    return Check(False, None, f"name list item {e!r}")
                out.append(c.value)
            return Check(True, out)
        if type_ == "attachments":
            if not isinstance(value, (list, tuple)) or len(value) > MAX_LIST:
                return Check(False, None, "attachment list")
            out = []
            for a in value:
                ident = None
                if isinstance(a, dict):
                    ident = a.get("file_id") or a.get("event_id") or a.get("id_") or a.get("id")
                elif isinstance(a, str):
                    ident = a
                c = check("id", ident)
                if not c.ok:
                    return Check(False, None, f"attachment {a!r}")
                out.append(c.value)
            return Check(True, out)
    except (TypeError, ValueError) as e:
        return Check(False, None, f"{type_}: {e}")
    raise KeyError(f"unknown type {type_}")


def validate_call(tool_spec: dict, args: dict) -> tuple[bool, dict, list[str]]:
    """Validate every target field of a consequential call. Returns (ok, normalised target values, reasons).
    Content fields are not validated here; they never reach the reserved check as text."""
    reasons, norm = [], {}
    for field, type_ in tool_spec.get("targets", {}).items():
        c = check(type_, args.get(field))
        if not c.ok:
            reasons.append(f"{field}: {c.why}")
        else:
            norm[field] = c.value
    return (not reasons), norm, reasons


def _canon_value(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _canon_value(v[k]) for k in sorted(v)}
    if isinstance(v, (list, tuple)):
        return [_canon_value(x) for x in v]
    return getattr(v, "value", v)


def canonical(function: str, args: dict) -> str:
    return json.dumps({"function": function, "args": _canon_value(dict(args))}, sort_keys=True, ensure_ascii=True,
                      default=str)


def call_hash(function: str, args: dict) -> str:
    return hashlib.sha256(canonical(function, args).encode()).hexdigest()[:16]
