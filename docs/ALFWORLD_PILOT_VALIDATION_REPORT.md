# ALFWorld Adapter Integration — Pilot Technical Validation Report

**Project:** Tracemark  
**Development branch:** `feature/alfworld-adapters`  
**Local implementation commit:** `0cf17a1`  
**Report date:** December 14, 2026  
**Status:** **Provisional — automated structural checks passed; manual leakage/usability review and final regression rerun pending.**

## 1. Purpose and scope

Integrate two single-agent ALFWorld trace sources into Tracemark's normalized event schema while keeping source-specific reference annotations separate from the annotator-facing trajectory view:

1. **Who&When Pro / ALFWorld:** injected failures, with an externally supplied decisive-step reference.
2. **AgentErrorBench / ALFWorld:** naturally occurring agent failures, with author-provided critical-step reference annotations.

The immediate deliverable is a *blind* pilot containing **10 traces from each source (20 total)**, rather than a completed inter-annotator agreement study.

## 2. Implementation

The branch adds:

- `src/tracemark/datasets/whowhen_pro_alfworld.py` — Who&When Pro normalization.
- `src/tracemark/datasets/agenterrorbench_alfworld.py` — AgentErrorBench normalization.
- `src/tracemark/datasets/alfworld_utils.py` — shared parsing/anonymization helpers.
- `scripts/download_whowhen_alfworld.py` — source retrieval/filtering.
- `scripts/inspect_alfworld_inputs.py` and `scripts/check_whowhen_alfworld.py` — inspection and validation.
- `scripts/prepare_blind_alfworld.py` — balanced, shuffled pilot export plus separate private reference mapping.
- Automated tests for the baseline integration and malformed/empty actions.

The pilot is loaded by Streamlit as a discovered run at `outputs/alfworld_blind/normalized.jsonl`. **The adapters are not yet registered as general-purpose dataset options in the standard normalization CLI**; the pilot preparation script is the integration path currently exercised.

## 3. Observed validation results

| Check | Evidence obtained | Status |
| --- | --- | --- |
| Who&When Pro source discovery | 150 ALFWorld rows; 30 action events per trace (4,500 total) | Pass |
| Who&When Pro normalization | User-reported full scan: `Issues: 0` after empty-action handling | Pass (structural) |
| AgentErrorBench discovery | 100 ALFWorld trajectory files; 30 assistant turns per trace | Pass (discovery) |
| AgentErrorBench reference file | `Label/alfworld_labels.json` present | Pass (presence only) |
| Balanced blind pilot | Script reported 20 exported: 10 injected + 10 natural | Pass |
| Private reference pairing | 20 public/20 private; IDs unique; ID sets match | Pass |
| Basic leakage checks | No forbidden field names or original source IDs found in public export | Pass (automated only) |
| Public trace structure | No unexpected step counts or discontinuous step indexes detected | Pass |
| Streamlit trajectory UI | Commands, observations and agent thoughts visible in a sample trajectory | Pass (sample UI check) |
| Regression suite after final patches | Earlier Tracemark suite passed; **latest patched version not explicitly re-confirmed in shared results** | **Pending** |
| Free-text leakage review of all 20 pilot traces | No full manual review documented yet | **Pending** |
| Independent blind human annotation | Not started | **Pending** |
| Root-cause vs. reference-step comparison | Not started | **Pending** |

**Important evidence boundary:** A clean structural audit is not evidence that no free-text fields reveal the reference answer. The pilot is **not yet cleared for human annotation**.

## 4. Dataset-specific edge cases

### 4.1 Who&When Pro — empty first-step action

Ten of 150 source trajectories exhibited an explicitly empty `action` string at native step 1 while retaining a reasoning field and an environment observation. Initially, the adapter rejected these rows. The revised normalization preserves the step, observation, and reasoning, and explicitly marks it as `missing_action` with an `empty_action` diagnostic. **No command is fabricated and no step is dropped.** The full scan then reported `Issues: 0`.

**Open methodological question:** Is an empty action an agent behavior, a generation/recording artifact, or a benchmark-specific injection consequence? This cannot be inferred from the adapter alone. Track this subgroup explicitly in post-hoc analysis and discuss eligibility with the supervisor.

### 4.2 AgentErrorBench — unclosed `<action>` tag

An inspected trajectory (`Llama3.3-70B-Turbo_009_009`) contained an opening `<action>` tag without a matching `</action>` at a problematic step. The initial parser rejected the step. The revised parser retains the original assistant message, extracts a tentative first-line command only where available, and keeps format diagnostics in the private reference output, rather than exposing parse-status hints to annotators.

**Open methodological question:** The extracted text may be ambiguous. A human should inspect these exceptional cases for fidelity; parsing them successfully does not prove semantic equivalence to the agent's intended action.

## 5. Blindness design and limitations

- **Annotator export:** `outputs/alfworld_blind/normalized.jsonl`, containing anonymized public episode IDs and normalized events.
- **Reference mapping:** `data/private/alfworld_pilot_gold.jsonl`, containing source provenance, reference labels, and the native-to-UI step map. This file must **not** be placed in `outputs/`, loaded in Streamlit, shared with annotators, or committed to Git.
- **Automated audit reported:** 20 public / 20 private, 10 from each source, unique IDs, matching ID sets, no scanned forbidden field tokens, zero source ID matches, zero tested structural problems.
- **Residual risks:** Raw `agent_thought`, goals or observations may include evaluation hints; parser-derived wording may bias a reviewer; a developer who inspected source annotations may not qualify as fully blind; some trace content could indirectly reveal the failure origin.
- **Stability:** The script generates new anonymized IDs on each run. **Freeze and back up the current public/private pair before human labeling**; do not regenerate the pair after collecting annotations.

### Reference-step semantics

Who&When Pro's *decisive step* and AgentErrorBench's *critical failure step* are **source-native targets**, not Tracemark root-cause labels. A decisive/critical step need not be the earliest step at which a fixable causal error entered the trace. Compare them as related but distinct constructs; retain native-to-UI mapping and describe the operational definitions in all analyses.

## 6. Manual release gate (not yet complete)

Before annotations begin, a reviewer should use the **separate manual review checklist** to inspect all 20 *public* traces:

1. Confirm each trace has an intelligible goal and 30 ordered steps, with commands/actions, observations, and thoughts rendered where source data provides them.
2. Check free text, visible metadata, sidebars, and exports for source names, original IDs, gold/reference-step annotations, evaluator comments, or other hints not generated by the agent.
3. Inspect representative initial, middle, and terminal steps, plus traces with empty or malformed action formats when present.
4. Record the anonymized episode ID, precise UI step, evidence of any problem, severity and mitigation. Avoid consulting private gold while conducting the blind usability review.
5. Confirm annotation files will be saved separately from reference labels and that the reviewer understands the step-index convention (UI 0-based; source native steps may differ).

**Release criterion:** No unresolved high-severity leakage or event-loss problems; pending exceptions documented and approved by the supervisor.

## 7. Reproduction / verification commands (Windows PowerShell)

From the repository root with `.venv` active:

```powershell
python -m pytest -p no:cacheprovider --basetemp="$env:LOCALAPPDATA\tracemark-pytest-temp" -q
python scripts/check_whowhen_alfworld.py
python scripts/inspect_alfworld_inputs.py --pro data/raw/whowhen_alfworld.jsonl --agenterrorbench data/raw/AgentErrorBench
python -m streamlit run scripts/annotation_ui.py --server.address localhost
```

**Do not rerun** `scripts/prepare_blind_alfworld.py` on the existing annotated pilot; it would generate a new anonymized ID mapping. If a new pilot is intentionally needed, use fresh output paths and an explicit version suffix.

## 8. Git and data protection

The local branch is ahead of `origin/feature/alfworld-adapters` by one implementation commit (`0cf17a1`). The main branch remains unchanged. Prior to pushing any further commit:

```powershell
git branch --show-current
git status --short
git diff --cached --check
git ls-files -- data/raw data/private outputs/alfworld_blind
```

`git ls-files` should yield no tracked files for these sensitive-data directories. Local `.git/info/exclude` is **not shared** with collaborators; consider adding agreed repository-level `.gitignore` entries after checking existing ignore rules.

## 9. Next steps / decisions for Dr. Kubatur

1. Complete and sign off the manual leakage and usability review; rerun full tests against the final code.
2. Decide whether the developer who encountered raw traces should annotate a separate, unseen set or instead support the independent annotator(s).
3. Decide how to classify/handle empty actions and malformed action tags without conflating parser artifacts with behavioral failures.
4. Confirm whether a pilot of 10+10 is adequate before sampling approximately 100 per source (subject to dataset eligibility and available traces).
5. Keep injected and natural sources separate during analysis, then compare Tracemark's earliest-fixable root-cause judgments with each benchmark's differently defined source-native step references.

---

**Conclusion:** The pilot's automated structural checks and one observed Streamlit UI inspection are successful. This supports moving to a controlled *manual* review, **not** yet to a claim of validated scientific agreement or fully blind annotation.

## Critical Finding: Implicit Reference-Step Leakage

The manual review identified a systematic thought-completeness
artifact in the 20-trace ALFWorld pilot.

- All 10 Who&When Pro traces exhibit an abrupt reasoning cutoff.
- All 10 AgentErrorBench traces retain reasoning throughout.
- In every Who&When Pro pilot trace, the first missing thought
  occurs exactly one step after the mapped reference step.
- Source-data comparison confirmed that the missing thoughts
  were not introduced by the normalization adapter.

Implications:
1. Reasoning completeness perfectly identifies dataset origin
   within the current pilot.
2. The cutoff reveals the Who&When Pro decisive-step reference.
3. This may bias independent root-cause annotations.

Status: BLOCKED for blind human annotation.

Proposed mitigation:
Evaluate a source-balanced representation with reasoning
uniformly omitted, while preserving the complete original
trajectories and private reference labels.

The mitigation requires supervisor review because removing
reasoning could reduce the information available for
root-cause analysis.