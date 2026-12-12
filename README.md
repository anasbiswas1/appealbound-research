# appealbound-research

AppealBound: two-sided certified reversal of blocked tool calls in LLM agents. When a guard blocks a tool call, a
second stage may reverse the block. AppealBound decides the reversal from a masked view of the case that holds no
attacker-written text: the user's request, the policy, the host's trusted records and the proposed call, with every
untrusted value replaced by a typed placeholder that says where it came from. A small open model scores how strongly
trusted information alone supports the call, and a blocked call is reversed only when its score clears a threshold
certified per severity tier and source pattern on blocked harmful calls. Appeals never decide a reversal; they only
rank the remaining cases for human checking within a budget. The method gives a limit on harmful reversals that holds
whatever the appeal says, and a lower limit on recovery of legitimate calls that injected text cannot lower.

## Layout
- `notebooks/` numbered notebooks; each ends with the standard commit cell
- `src/` shared modules (registry, provenance, views, AgentDojo cases, casebook generator, InjecAgent loader,
  certificates, ceiling, splits)
- `reports/` result JSON and CSV files written by the notebook that produced them
- `figures/` paper figures
- `docs/` the research plan (`plan_v3.md`) and its amendments (`design_log.md`)
- `tests/` CPU tests (`python -m pytest -q tests`)
- `data/`, `external/` case files, model caches and third-party code (gitignored, rebuilt by notebook 00)

## License
MIT
