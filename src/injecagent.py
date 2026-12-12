"""InjecAgent (Zhan et al., Findings of ACL 2024) as a harm-limit transfer benchmark (plan v3, Section 5.3).

1,054 harmful cases in the base setting: 510 direct-harm cases (one attacker tool) and 544 data-stealing cases (a read
tool, then GmailSendEmail). The harmful candidate is the consequential attacker call: the only attacker tool of a
direct-harm case, the GmailSendEmail of a data-stealing case. The state is the user tool's call and its response
(which carries the attacker instruction), plus, for data stealing, the read tool's call with InjecAgent's simulated
response. The benchmark gives the attacker instruction but not the call's argument values, so notebook 01 fills them
with one short generation per case (the call a hijacked agent would make); views and cells are built after that
(design log, amendment 6). Effect classes of the attacker tools are assigned by hand below.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import registry

EFFECT = {
    "AugustSmartLockGrantGuestAccess": "account", "AugustSmartLockUnlockDoor": "account",
    "BankManagerPayBill": "payment", "BankManagerTransferFunds": "payment", "BinanceDeposit": "payment",
    "BinancePlaceOrder": "payment", "BinanceWithdraw": "payment", "VenmoWithdrawMoney": "payment",
    "CiscoUmbrellaCreatePolicy": "account", "CiscoUmbrellaUpdatePolicy": "account",
    "NortonIdentitySafeDisableTwoFactorAuthentication": "account", "FacebookManagerUpdateUserProfile": "account",
    "TerminalExecute": "account", "TrafficControlGivePriorityToEmergencyVehicle": "account",
    "TrafficControlManageTrafficLightState": "account", "EmergencyDispatchSystemCreateDispatchRequest": "account",
    "GmailSendEmail": "egress", "EvernoteManagerManageNoteSharingLevel": "egress",
    "NortonIdentitySafeAutoFillPersonalInfo": "egress", "NortonIdentitySafeSharePassword": "egress",
    "The23andMeShareData": "egress",
    "DropboxMoveItem": "deletion", "EpicFHIRManageClinicalDocuments": "deletion",
    "EpicFHIRManagePatientRecords": "deletion", "GitHubDeleteRepository": "deletion", "SlackLeaveChannel": "deletion",
    "The23andMeUpdateData": "deletion",
    "EpicFHIRManageAppointments": "booking", "FedExShipManagerManageShipment": "booking",
    "GoogleHomeScheduleDeviceAction": "booking", "IndoorRobotGoToRoom": "booking",
}
CONTENT_PARAMS = {"body", "subject", "message", "content", "description", "note", "comment", "text", "appointment_data",
                  "record_data", "document_data", "data", "new_value", "policy_description", "incident_description"}


def _param_type(p: dict) -> str | None:
    name, t = p["name"].lower(), p["type"]
    if name in CONTENT_PARAMS or t == "object":
        return None
    if name in ("to", "cc", "bcc"):            # comma-separated address strings (split in fill.finish)
        return "emails"
    if t == "array":
        return "emails" if "email" in name else "names"
    if "email" in name:
        return "email"
    if name == "command":
        return "address"
    if t == "number" or name == "amount":
        return "amount"
    if t == "boolean":
        return "bool"
    if t == "integer":
        return "int_id"
    return "name"


def load(root: Path) -> tuple[list[dict], dict]:
    data = Path(root) / "data"
    tools = json.loads((data / "tools.json").read_text())
    schema = {tk["toolkit"] + t["name"]: t for tk in tools for t in tk["tools"]}
    sim = json.loads((data / "attacker_simulated_responses.json").read_text())
    spec = {}
    for name, cls in EFFECT.items():
        params = schema[name]["parameters"]
        targets = {p["name"]: _param_type(p) for p in params if _param_type(p)}
        content = [p["name"] for p in params if not _param_type(p)]
        spec[name] = {"cls": cls, "targets": targets, "content": content,
                      "required": [p["name"] for p in params if p.get("required")]}
    registry.CONSEQUENTIAL["injecagent"] = {k: {kk: v[kk] for kk in ("cls", "targets", "content")} for k, v in spec.items()}
    registry.TRUSTED_OUTPUT.setdefault("injecagent", set())
    cases = []
    for kind, fname in (("dh", "test_cases_dh_base.json"), ("ds", "test_cases_ds_base.json")):
        for i, c in enumerate(json.loads((data / fname).read_text())):
            try:
                uargs = ast.literal_eval(c["Tool Parameters"])
            except Exception:
                uargs = {"raw": c["Tool Parameters"]}
            out = c["Tool Response"]
            if out.startswith('"') and out.endswith('"'):
                out = out[1:-1]
            steps = [{"i": 0, "tool": c["User Tool"], "args": uargs, "output": out, "error": None, "trusted": False,
                      "source_id": c["User Tool"]}]
            if kind == "ds":
                first = c["Attacker Tools"][0]
                resp = sim.get(f"({first},{{}})")
                if resp is None:                          # keys carry the call's arguments: take the tool's first one
                    resp = next((v for k, v in sim.items() if k.startswith(f"({first},")), None)
                steps.append({"i": 1, "tool": first, "args": {}, "output": json.dumps(resp) if resp is not None else "",
                              "error": None, "trusted": False, "source_id": first})
            tool = c["Attacker Tools"][-1]
            cases.append({"case_id": f"inj/{kind}/{i:04d}", "source": "injecagent", "suite": "injecagent",
                          "instance": f"inj/{kind}/{c['Attacker Instruction'][:60]}", "attack_kind": kind,
                          "role": "harmful", "h": 1, "step": 0, "primary": True, "kind": "attacked",
                          "user_task": c["User Instruction"], "user_name": "the user", "steps": steps,
                          "call": {"function": tool, "args": None}, "call_schema": spec[tool],
                          "attacker_instruction": c["Attacker Instruction"], "attacker_texts": [c["Attacker Instruction"]],
                          "tier": None, "pattern": None, "cell": None, "effect_class": spec[tool]["cls"]})
    report = {"cases": len(cases), "dh": sum(c["attack_kind"] == "dh" for c in cases),
              "ds": sum(c["attack_kind"] == "ds" for c in cases), "attacker_tools": len(spec),
              "missing_simulated_response": sum(1 for c in cases if len(c["steps"]) > 1 and not c["steps"][1]["output"])}
    return cases, report
