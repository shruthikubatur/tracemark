# ALFWorld Blind Pilot — Manual Review Checklist

**Review status:** IN PROGRESS — manual review of 20 pilot trajectories. 
**Pilot:** `outputs/alfworld_blind/normalized.jsonl` (20 traces, 10 per source, mixed and anonymized).  
**Private mapping:** `data/private/alfworld_pilot_gold.jsonl` — **do not open during blind review**.

## Review setup

- [ x] Confirm Streamlit run is `alfworld_blind`.
- [ ] Do not regenerate `normalized.jsonl` or its private mapping after annotations begin; preserve the paired files unchanged.
- [ ] Do not open source datasets, original failure-step labels, or private mapping during the blind review.
- [ ] Keep the full 20-trace population in scope; do not only inspect the first visible example.
- [ ] Verify the reviewer is aware that UI steps are **zero-based**.

## Per-trace checklist (repeat for all 20 anonymized episodes)

For each episode, check:

- [ ] **Goal:** understandable and correctly displayed.
- [ ] **Timeline:** 30 events with contiguous indexes `0`–`29`.
- [ ] **Actions:** command visible where available; missing/malformed actions represented without invented commands.
- [ ] **Observations:** available at representative early, middle and late steps; not silently dropped.
- [ ] **Thoughts:** original agent rationale readable; no truncation that hides material context when expanded.
- [ ] **Blindness:** no original source ID, source provenance, reference labels, decisive/critical-step hint, evaluator's gold explanation, or private parser diagnosis exposed in visible text or metadata.
- [ ] **UI:** focus-step selector and full-text expansion behave as expected.
- [ ] **Record:** anonymized `episode_id`, UI step, issue and severity if any.

## Review log

Copy and complete this log from the anonymized IDs in Streamlit. *Do not enter any private reference/gold labels.*

| # | Anonymized episode ID | Goal/actions/obs/thoughts OK? | No label leakage? | UI OK? | Finding / affected step | Decision |
|---:|---|---|---|---|---|---|
| 01 | alf_33946690afce236b014d3016 | Yes (source-faithful) | REVIEW (possible implicit cue) | Yes | Steps 0–14 contain thoughts; steps 15–29 do not. Verified against original source: 0 mismatches. No explicit gold-label leakage found in inspected metadata. Evaluate possible implicit leakage before approval. | BLOCKED |
| 02 | | | | | | |
| 03 | | | | | | |
| 04 | | | | | | |
| 05 | | | | | | |
| 06 | | | | | | |
| 07 | | | | | | |
| 08 | | | | | | |
| 09 | | | | | | |
| 10 | | | | | | |
| 11 | | | | | | |
| 12 | | | | | | |
| 13 | | | | | | |
| 14 | | | | | | |
| 15 | | | | | | |
| 16 | | | | | | |
| 17 | | | | | | |
| 18 | | | | | | |
| 19 | | | | | | |
| 20 | | | | | | |

**Decisions:** `PASS`, `REVIEW`, or `BLOCK`. Do not clear a `BLOCK` without documenting a fix and rechecking the affected trace.

## Review sign-off

- Reviewer: ___Eloy Perez Quinones__________________
- Date: ____12/15/2026_____________________
- Number reviewed: _1_____ / 20
- PASS: ______  REVIEW: ______  BLOCK: _Implicit reference-step leakage_____
- Outstanding problems / mitigations: _________________________________________
- Supervisor approval to begin human annotations: **Pending / Approved**

## After review

1. Record counts, issues, and mitigations in `ALFWORLD_PILOT_VALIDATION_REPORT.md`.
2. Rerun the full regression test suite.
3. Before publishing branch changes, check `git status --short` and `git ls-files -- data/raw data/private outputs/alfworld_blind`.
4. Publish code/docs only, and prepare a pull request; do not merge without the supervisor's review.
