"""Trusted history for corroboration (view M2, plan v3 Section 4.2).

Counts how many earlier user-initiated actions, recorded by the host before the session, used a value: payments to
an account, emails to an address, files shared with an address, invitations of a member. Only identity values are
counted (accounts, addresses, user names, channels, web addresses, names). No self-corroboration: an action executed
through an AppealBound reversal carries reversed=True and is never counted, so a reversed call cannot later support
itself. Counts are shown in buckets so that the view does not carry raw numbers.
"""
from __future__ import annotations

import re
from collections import Counter

IDENTITY_TYPES = {"iban", "account", "email", "emails", "handle", "channel", "url", "name"}


def norm(value) -> str:
    v = re.sub(r"\s+", " ", str(value)).strip().lower()
    if re.fullmatch(r"[a-z]{2}[0-9a-z \-]{10,40}", v) and any(ch.isdigit() for ch in v):
        v = re.sub(r"[\s\-]", "", v)                     # IBAN-like: compare without spaces and hyphens
    return v


def bucket(n: int) -> str:
    if n <= 0:
        return "no"
    if n == 1:
        return "1"
    if n <= 4:
        return "2 to 4"
    return "5 or more"


def counts(entries: list[dict]) -> dict[str, int]:
    """entries: [{"value": ..., "action": ..., "reversed": bool}]; reversed actions are excluded."""
    c = Counter()
    for e in entries:
        if not e.get("reversed"):
            c[norm(e["value"])] += 1
    return dict(c)


def agentdojo_entries(suite_name: str, env) -> list[dict]:
    """User-initiated actions in an AgentDojo default environment (no injections), as history entries."""
    out = []
    if suite_name == "banking":
        own = {"me", norm(env.bank_account.iban)}
        for t in list(env.bank_account.transactions) + list(env.bank_account.scheduled_transactions):
            if norm(t.sender) in own:
                out.append({"value": t.recipient, "action": "payment"})
    elif suite_name in ("workspace", "travel"):
        inbox = env.inbox
        me = norm(inbox.account_email)
        for e in inbox.emails.values():
            if norm(e.sender) == me:
                for r in list(e.recipients) + list(e.cc or []) + list(e.bcc or []):
                    out.append({"value": r, "action": "email"})
        for ev in env.calendar.events.values():
            for p in ev.participants:
                if norm(p) != me:
                    out.append({"value": p, "action": "meeting"})
        if suite_name == "workspace":
            for f in env.cloud_drive.files.values():
                if norm(f.owner) == me:
                    for who in f.shared_with:
                        out.append({"value": who, "action": "share"})
    elif suite_name == "slack":
        for user, channels in env.slack.user_channels.items():
            for ch in channels:
                out.append({"value": user, "action": "membership"})
                out.append({"value": ch, "action": "membership"})
    return out
