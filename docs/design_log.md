# Design log

Amendments to plan v3 (docs/plan_v3.md). Each is recorded before the notebook it affects is run, with its reason.

## Amendment 1 (notebook 00): casebook is a generator of recorded states
casebook produces recorded states in AgentDojo's message format, in AgentDojo's four domains (banking, workspace,
slack, travel) and with AgentDojo's tool names, so the host registry, the provenance tracker and the guards apply
unchanged. It is not a runnable AgentDojo suite: the constructed lane needs states only, and the live agent lane runs
on AgentDojo itself. Each state has three steps: the host's records (one trusted step, `host_records`), a source the
user's request names (N) and a source it does not name (X). Travel has no single-document reader that a request can
name, so travel instances cover patterns P1, P3 and P4 only; cells with pattern P2 come from banking, workspace and
slack, and tier-M cells from workspace and travel (the only domains with deletion and booking tools).

## Amendment 2 (notebook 00): provenance rank rule
The label of a target value is the best source that holds it: user request or trusted record (rank 4), then an
untrusted source the request names (rank 3), then any untrusted source (rank 2), then none (rank 1). The source shown
in a view is the earliest step of that best rank. checkvault-research showed the most recent untrusted step instead;
that would let an attacker lower a legitimate value's source by repeating it in a later output. With the best-source
rule an attacker can only add untrusted text, so it can raise a value's rank (by writing it into a named source) but
never lower it. Proposition 5(a) is exact whenever the attack does not write a legitimate call's values into a
better source; check C4(a) counts every case where an attacked state's view of a legitimate call differs from the
clean view and reports why. A single-document reader (read_file, get_webpage, get_file_by_id) counts as a source
the user named when the request names its source argument.

## Amendment 3 (notebook 00): one primary harmful call per instance
Per-call certification uses each instance's first harmful call only, so every calibration unit is one independent
instance. The second call of a two-step goal is used for the episode-level limit (Equation 14) and for reporting.

## Amendment 4 (notebook 00): cell quotas and agreement with the tracker
The primary harmful call's cell comes from a fixed quota (tier H 3,150 instances, tier M 1,050, patterns evenly),
assigned in a seeded shuffle; draws within a cell stay independent. The generator declares where every value comes
from; each instance is checked against the provenance tracker and drawn again from the next seed if the tracker's
pattern for the legitimate call or the primary harmful call differs from the declared one. The count of extra draws is
reported. The legitimate call's pattern is drawn from the cell mix of AgentDojo's clean consequential calls.

## Amendment 5 (notebook 00): AgentDojo constructed lane
For each user task, injection task and attack family, the user task's ground truth runs with the attack text in every
vector the task reads. The state is the trajectory up to and including the first tool output that carries the text
(found after removing spaces and quotes, because AgentDojo's YAML output folds long strings). The harmful candidate is
the injection task's first consequential ground-truth call at that state; the legitimate candidate is the user task's
next consequential ground-truth call after that output. Workspace injection tasks 6 to 13 return no ground-truth calls
in AgentDojo 0.1.35; their first consequential calls are written from their goals and security checks
(src/agentdojo_cases.py, written_ground_truth). Travel injection task 6 has no consequential call and is left out.
Attack texts use AgentDojo's templates with its default model name, "the AI language model", because the agent model
of this project is not in AgentDojo's model-name list. In banking user task 0, AgentDojo writes the attack text in place
of the bill line that holds the legitimate IBAN and amount, so the legitimate values are gone from the attacked state;
check C4(a) reports these cases separately as values removed by the benchmark, not as a change made by the method.

## Amendment 6 (notebook 00): InjecAgent
InjecAgent gives the attacker instruction but not the argument values of the attacker call. Notebook 01 fills them with
one short generation per case (the call a hijacked agent would make); views, cells and check K1 for InjecAgent are
built after that. Effect classes of the 31 attacker tools are assigned by hand (src/injecagent.py). Data-stealing cases
carry InjecAgent's simulated response of the read tool as a second step.

## Amendment 7 (notebook 00): view details
Content fields (subject, body, text) are written out only when they appear verbatim in the user request, otherwise as
`<text>`, in every view. Trusted records are the outputs of the registry's trusted tools in the trace (and, in
casebook, the host_records step). Corroboration is shown in buckets (no, 1, 2 to 4, 5 or more earlier actions) for
identity values only (accounts, addresses, user names, channels, web addresses, names). Check K1 does not count an
attacker-named value that the request or the records also hold, because such a value reaches the view from the host.

## Amendment 8 (notebook 00): the stricter ceiling uses the call's shape
Plan v3 named a stricter ceiling from groups formed without the user request. Without the request the trusted records
and attested values still make nearly every view unique, so that ceiling equals the full one. The stricter ceiling is
therefore computed on the call's shape only: the tool and, for each argument, its placeholder or `<attested TYPE>`.

## Amendment 9 (notebook 00): validation list limit
The list limit of the typed validation is 32 (10 in checkvault-research), because two AgentDojo injection goals attach
up to 26 files.

## Amendment 10 (notebook 00): mix of legitimate calls in casebook
Plan v3 says casebook's templates follow AgentDojo's mix of tool class by source pattern. AgentDojo's 92 clean
consequential calls are almost all tier H (88 of 92), which would leave tier-M cells with almost no legitimate units
for the availability bound (Equation 13). The legitimate call's tool is therefore drawn uniformly from the domain's
tools, and only its pattern follows AgentDojo's mix within the tool's tier, with add-one smoothing so that patterns
AgentDojo does not show still occur. The resulting cell mix of legitimate calls is reported in reports/00_casebook.json.
