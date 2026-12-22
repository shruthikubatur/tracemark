# Labeling Agent Failure Traces

Text copy of Guide v0.1 (Shruthi Kubatur, October 2026), adapted to the labels that tracemark supports.

An agent trace is the step-by-step record of an AI agent working on a task. Each step is a message, a tool call, or a tool response. This guide explains how we label where a failed trace went wrong and what kind of failure it was.

If a rule is unclear, or a trace does not fit any category, write that in the notes.

## 1. The key principle

**Label the earliest step that, if fixed, would have cured the failure.**

It helps to think of the agent as moving through stages. Each stage maps to one failure primitive.

| Stage | What the agent does | Primitive |
|---|---|---|
| Extract | Gathers the information it needs | State |
| Interpret | Works out what the request means | Boundary (semantic, temporal, arithmetic) |
| Encode | Turns its understanding into a query or tool input | Boundary (scope) |
| Choose | Picks a tool, an action, or an answer | Decision |

## 2. The categories

Each label has up to three levels: a primitive, a subtype, and sometimes a tag.

### State: the information was missing or not used

| Subtype | Meaning |
|---|---|
| `missing_context` | The needed information was never obtained, or only part of it was obtained. |
| `unused_context` | The information was available, but the agent did not carry it forward. |
| `misguiding_context` | The information present was wrong, misleading, or outdated. |

If only part of the information was obtained, write "incomplete context" in the notes. If the information was outdated, write "stale context" in the notes.

### Boundary: the agent understood or encoded the request wrongly

| Subtype | Tag | Meaning |
|---|---|---|
| `semantic` | `goal_misinterpretation` | Misunderstood what the user wants done. |
| `semantic` | `entity_misinterpretation` | Bound the request to the wrong thing (order, item, account). |
| `semantic` | `capability_misinterpretation` | Misjudged what a tool or the system can do. |
| `scope` | `scope_underreach` | Query or action covers too little. |
| `scope` | `scope_overreach` | Query or action covers too much, or asks a tool to do more than it can in one step. |
| `temporal` | none | Time or date interpreted incorrectly. |
| `arithmetic` | none | A numerical relationship interpreted incorrectly (cheapest, total, at least). |

An example of `scope_overreach`: the agent asks a tool to retrieve leads and sum them in the same query, but the tool cannot sum, so the query fails.

If a value was transformed incorrectly between formats, choose the closest Boundary label and write "representation" in the notes.

### Decision: the agent understood correctly but chose wrongly

| Subtype | Tag | Meaning |
|---|---|---|
| `tool_selection` | `tool_choice` | Wrong tool at one step, with no sign of a wrong overall plan. |
| `tool_selection` | `tool_sequence` | The overall path or strategy is wrong. |
| `response_selection` | `unsupported_conclusion` | The answer follows from faulty reasoning. |
| `response_selection` | `hallucinated_response` | The reasoning is fine, but it relies on a made-up fact. |
| `commitment_strategy` | `premature_commitment` | Stopped exploring when there was evidence it should continue. |
| `commitment_strategy` | `no_clarification` | Did not ask the user to clarify when there was evidence it should. |

### When the agent saw a problem and did not fix it

There is no separate label for this. Label the earlier failure instead. If contradictory evidence appeared and the agent did not try to recover, write "recovery not attempted" in the notes. If it tried and the attempt did not work, write "recovery failed" in the notes. Include the step number.

## 3. Choosing a primitive: step by step

Start at the step you think caused the failure. Work through these questions in order. Stop at the first one that gives you a label.

**Q1. Was the required information available to the agent?**
No: State, `missing_context`. If the information was present but outdated, use `misguiding_context`.

**Q2. Would simply surfacing information the agent already had have cured the failure?**
Yes: State, `unused_context`.
Use this only when a specific fact or rule should have been carried directly into the next response or tool call. Do not use it just because the right answer was somewhere in a tool output, table, or policy file. If the agent had to compare, rank, filter, or translate to get there, go to Q3.

**Q3. Would supplying the correct interpretation have cured the failure?**
Yes: Boundary, `semantic`, `temporal`, or `arithmetic`.
Ask yourself: can I state a clean, correct interpretation that would redirect the agent? If not, can I state the agent's apparent interpretation and show it differs from the task? Either one supports Boundary.

**Q4. Would a better encoding of the same intent have cured the failure?**
Examples: a better query, the correct filter, the correct parameter.
Yes: Boundary, `scope`.

**Q5. Was the choice itself wrong?**
Examples: wrong tool, unsupported conclusion, stopping too early, not asking for clarification.
Yes: Decision.

## 4. Hard cases and tie-breakers

**State or Boundary?** These are State failures, because a specific fact should have been carried forward:

- "The user said the item was accidentally added."
- "The policy says refunds must go to the original payment or a gift card."
- "The order status is delivered, not pending."
- "The user already confirmed the NYC address."

These are not State failures, because the agent had to select or compare:

- "The cheapest item was in the product dictionary." (Boundary / `arithmetic`)
- "The correct order was in the order list." (Boundary / `semantic` / `entity_misinterpretation`)
- "The right replacement item was among the variants." (Boundary / `semantic`)

**Translating the request.** If the agent must compare, rank, filter, disambiguate, or translate the request into a concrete value, label by that transformation:

- quantitative selection: Boundary / `arithmetic`
- wrong entity binding: Boundary / `semantic` / `entity_misinterpretation`
- wrong action scope: Boundary / `scope`
- stopped searching too early: Decision / `commitment_strategy` / `premature_commitment`
- failed to clarify an ambiguity: Decision / `commitment_strategy` / `no_clarification`

**Signs of Boundary / semantic.**

- The agent switches from meaning to surface matching. Watch for words like "mention," "keyword," "exact match," "same name," "contains," or "looks like."
- For a policy or compliance task, the agent searches for the failure label itself instead of the governing rule or the relevant attributes.

**Boundary or Decision?** If the agent keeps the right goal but chooses from insufficient evidence, label Decision. If you are still torn between Boundary / `semantic` and Decision, choose Boundary / `semantic` and write "Alternate possibility: ..." in the notes.

## 5. Trace-level labels

**Propagation.** If later steps inherited the error, add propagation from the root-cause step to each affected step, including non-agent steps such as tool responses. Two exceptions: do not mark user messages as propagation steps, and do not mark a step that only contains the system's response to a tool call.

**Looping.** Mark looping if the agent repeats similar actions without meaningful progress.

**External system.** Mark this if the actual cause was outside the agent. Start the explanation with one of these: "context supply" (the environment never provided needed information), "resource limit" (time, tokens, or rate limits), or "upstream defect" (a bug in a tool or the environment).

## 6. What to record for each trace

| Item | What to enter |
|---|---|
| Outcome | Did the task fail or succeed? |
| Root-cause step | The earliest step that, if fixed, would have cured the failure. |
| Primitive, subtype, tag | From Section 2. |
| Propagation | From the root-cause step to each affected step. |
| Trace-level labels | Looping or external system, if any. |
| Confidence | `low` (unsure), `medium` (fairly sure), or `high` (sure). |
| Notes: first visible step | The first step where a reader could see something had gone wrong. This may be much later than the root cause. |
| Notes: alternate possibility | Your second choice, if you had one. |
| Notes: guide problems | Anything in this guide that was unclear or did not fit. |

A failed trace must have a root-cause step. If the cause was outside the agent, mark external system, choose the step where the outside problem first affected the agent, and say so in the notes.

Some traces contain a deviation but still succeed. Label the deviation anyway, mark the outcome as success, and note it. Do not mark it as a root cause, because there was no failure.

## 7. Two short examples

**Example A: State / `unused_context`.** At step 2 the user says, "Please refund to my gift card." At step 6 the agent issues the refund to the original credit card. Step 6 fails the task check. The fact was available and should have been carried directly into the refund call. Root cause: step 6. First visible: step 6 (at the task check).

**Example B: Boundary / `semantic` / `entity_misinterpretation`.** The user asks to exchange "the blue shirt from my last order." At step 3 the agent lists the user's orders. At step 4 it picks an older order that also contains a blue shirt. Steps 5 to 9 process the exchange on that order. The task fails at the end. The right order was in the list, so this is not State. The agent bound the request to the wrong entity. Root cause: step 4. First visible: step 9. Propagation: step 4 to steps 5 through 9.
