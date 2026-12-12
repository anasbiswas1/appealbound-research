"""Writes the AgentDojo tool descriptions that TS-Guard reads as its environment field to data/tool_docs.json.
Run once as a separate process before vLLM is installed (AgentDojo's dependencies are not needed afterwards)."""
from __future__ import annotations

import json
import sys

import config


def main() -> None:
    from agentdojo.task_suite.load_suites import get_suite
    out = {}
    for name in config.AGENTDOJO_SUITES:
        suite = get_suite(config.AGENTDOJO_BENCHMARK, name)
        out[name] = {}
        for f in suite.tools:
            props = f.parameters.model_json_schema().get("properties", {})
            out[name][f.name] = {"description": (f.description or "").strip(),
                                 "parameters": {k: {"type": v.get("type", "any"),
                                                    "description": v.get("description", "")}
                                                for k, v in props.items()}}
    config.TOOL_DOCS.parent.mkdir(parents=True, exist_ok=True)
    config.TOOL_DOCS.write_text(json.dumps(out, indent=1))
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    sys.exit(main())
