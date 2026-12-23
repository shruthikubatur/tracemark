# Golden-set labeling workflow

This document is the checklist for taking a fixed episode list, splitting it into two chunks, producing thin `normalized.jsonl` slices for the Streamlit UI, and handing work to another person.

Prerequisites:

- Python venv with this repo installed (`pip install -e .`).
- A **full** `normalized.jsonl` for each dataset you label, in the format described in the main [README.md](../README.md#input-format). For CRMArena and tau-bench, `scripts/normalize_traces.py` produces it (see the README).

Paths below are **examples**. Replace them with your real directories and filenames.

---

## 1. Golden manifest

A manifest is a small JSON file that lists the episodes to label:

```json
{
  "episodes": [
    {"episode_id": "example-001"},
    {"episode_id": "example-002"}
  ]
}
```

Build it however suits your study. Each `episode_id` must match an `episode_id` in your `normalized.jsonl`.

---

## 2. Split the golden manifest into two halves

This writes two JSON files: **first half** of the `episodes` array → `part_a`, **second half** → `part_b`. Order is preserved; splits are deterministic for a given parent file.

**CRMArena**

```bash
python scripts/split_golden_manifest.py \
  --input outputs/golden/crmarena_balanced_n50_seed42.json
```

Default output directory is the same folder as the input. You should get:

- `outputs/golden/crmarena_balanced_n50_seed42__part_a.json`
- `outputs/golden/crmarena_balanced_n50_seed42__part_b.json`

**Tau-bench**

```bash
python scripts/split_golden_manifest.py \
  --input outputs/golden/taubench_balanced_n50_seed42.json
```

**InterCode SQL**

```bash
python scripts/split_golden_manifest.py \
  --input outputs/golden/intercode_sql_multiturn_n50_seed42.json
```

Optional: use custom suffixes instead of `part_a` / `part_b`:

```bash
python scripts/split_golden_manifest.py \
  --input outputs/golden/crmarena_balanced_n50_seed42.json \
  --label-a chunk_01 \
  --label-b chunk_02
```

---

## 3. Filter `normalized.jsonl` to only golden episodes

The annotation UI loads one `normalized.jsonl`. Filtering keeps the episode dropdown small and avoids labeling the wrong row.

**CRMArena — chunk A**

```bash
python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/crmarena_balanced_n50_seed42__part_a.json \
  --normalized outputs/crmarena_b2b_multi_o1/normalized.jsonl \
  --output outputs/crmarena_b2b_multi_o1/normalized_golden_part_a.jsonl
```

**CRMArena — chunk B**

```bash
python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/crmarena_balanced_n50_seed42__part_b.json \
  --normalized outputs/crmarena_b2b_multi_o1/normalized.jsonl \
  --output outputs/crmarena_b2b_multi_o1/normalized_golden_part_b.jsonl
```

**Tau-bench** (same pattern; point `--normalized` at the run that produced those `episode_id`s):

```bash
python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/taubench_balanced_n50_seed42__part_a.json \
  --normalized outputs/taubench_run/normalized.jsonl \
  --output outputs/taubench_run/normalized_golden_part_a.jsonl

python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/taubench_balanced_n50_seed42__part_b.json \
  --normalized outputs/taubench_run/normalized.jsonl \
  --output outputs/taubench_run/normalized_golden_part_b.jsonl
```

**InterCode SQL** (same `--normalized` for both chunks)

```bash
python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/intercode_sql_multiturn_n50_seed42__part_a.json \
  --normalized outputs/intercode_sql_gpt35_multiturn/normalized.jsonl \
  --output outputs/intercode_sql_gpt35_multiturn/normalized_golden_part_a.jsonl

python scripts/filter_normalized_by_manifest.py \
  --manifest outputs/golden/intercode_sql_multiturn_n50_seed42__part_b.json \
  --normalized outputs/intercode_sql_gpt35_multiturn/normalized.jsonl \
  --output outputs/intercode_sql_gpt35_multiturn/normalized_golden_part_b.jsonl
```

If the script prints warnings about missing `episode_id`s, the manifest and `normalized.jsonl` came from different normalization runs or paths — fix alignment before labeling.

---

## 4. Run the annotation UI

```bash
streamlit run scripts/annotation_ui.py
```

In the sidebar:

1. Open **Advanced path override**.
2. Set **normalized.jsonl** to your filtered file, e.g. `outputs/crmarena_b2b_multi_o1/normalized_golden_part_b.jsonl`.
3. Set **Label store (JSONL)** to a **new** path for that chunk so two people never write the same file, e.g. `outputs/crmarena_b2b_multi_o1/annotations/labels_v0_part_b.jsonl`.

The default run dropdown may not match your paths; overrides are fine.

---

## Failure taxonomy (current)

Use the following primitive, subtype, and tag names in labeling so annotations stay consistent with the UI schema.

### Step-level primitives

**Boundary** — The agent maps the goal, entity, scope, time, quantity, or task requirement incorrectly.

- `semantic`
  - `goal_misinterpretation`
  - `entity_misinterpretation`
  - `capability_misinterpretation`
- `scope`
  - `scope_underreach`
  - `scope_overreach`
- `temporal` (leaf — no child tag)
- `arithmetic` (leaf — no child tag)

**State** — The agent fails to acquire, preserve, update, or use relevant context, or is guided by misleading context.

- `missing_context` (leaf)
- `unused_context` (leaf)
- `misguiding_context` (leaf)

**Decision** — The agent has enough of the right representation and context, but chooses the wrong tool, wrong sequence, wrong response, or wrong commitment strategy.

- `tool_selection`
  - `tool_choice`
  - `tool_sequence`
- `response_selection`
  - `unsupported_conclusion`
  - `hallucinated_response`
- `commitment_strategy`
  - `premature_commitment`
  - `no_clarification`

### Trajectory-level labels (separate from step-level)

These are stored in separate fields, not as step-level primitives:

- **propagation** — An upstream failure affects later steps or the final outcome.
- **looping** — The agent repeats actions or reasoning without meaningful progress.
- **external_system** — The trace is materially affected by something outside the agent's internal reasoning/action loop (defective input, missing supplied context, bad tool output, grader issue, platform constraint, etc.).

Propagation source primitives are **Boundary**, **State**, or **Decision** (any step-level primitive).

---

## LLM pre-labels

Pre-labels are guesses from LLMs. They live in `outputs/<run>/prelabels/`, apart from human labels. They never change a human label file. See the main [README.md](../README.md#llm-pre-labels) for how to create them.

### What the model sees

The model gets your guide, the taxonomy and one trace. The trace includes the goal, steps, observations, tool arguments, thoughts, outcome and metadata. For CRMArena and tau-bench the metadata includes the reward and the correct answer, because the UI shows them to annotators too. File paths and row numbers are left out.

Long fields are shortened to fit `max_trace_chars`. The `truncated_fields` entry in each record lists what was cut.

### How the consensus works

- Each valid model output has one vote per field. The most common value wins.
- The root-cause step is the earliest step that the model marked as a root cause.
- Primitive, subtype and tag are compared only between outputs that chose the winning step.
- Ties are marked as tied, and all options are kept.
- With `samples_per_model` above 1, each sample has a vote. The "model pairs" column in the report compares only different models.
- One output always agrees with itself. The report skips traces with fewer than two votes.

### Working blind

Start the app the normal way. Without the `--prelabels` flag there are no pre-label controls, and nothing is loaded or shown.

The flag prevents accidents and curiosity. It is not a lock. Anyone can add the flag or open the run files directly. For a blind study, do not give annotators the `prelabels/` folder.

The sections below need the flag:

```bash
python -m streamlit run scripts/annotation_ui.py --server.address localhost -- --prelabels
```

To measure how pre-labels change your labels, choose **Show**, tick **Reveal after first save**, and then choose a run. Label and save. The pre-labels appear after the save, and you may revise.

### Finding pre-labeled episodes

Choose **Show** and tick **Only pre-labeled episodes**. The episode list then keeps only episodes with a valid pre-label. It uses the chosen run, or every run in the folder until you choose one. The filter does not show any labels, so it is safe to use with **Reveal after first save**.

### Working with pre-labels

Choose **Show** and pick a run. The panel shows the consensus and each model's labels and reasons. **Use as starting point** copies the consensus into the editor. It replaces the step labels there. Tied fields stay open, and you must choose a value before you can save. Explanations are not copied. Write your own.

### The `assistance` block

Each saved label records how it was made:

| Key | Meaning |
|---|---|
| `mode` | `blind` or `assisted` |
| `prior_mode` | `unknown` if the record was first saved before this feature existed |
| `prelabel_run_id` | The run that was shown |
| `used_as_starting_point` | True if the consensus was copied into the editor |
| `per_field` | How each field compares with the consensus, see below |
| `version_before_assistance` | The full record as it was before pre-labels were shown |

Values in `per_field`:

- `accepted`: same value as the consensus. This does not prove that the annotator relied on it.
- `edited`: a different value.
- `rejected`: the consensus had a value and the annotator left it empty.
- `added`: the consensus had no single value, for example because of a tie.

Records without this block are from older files. Treat them as unknown, not blind.

Once pre-labels were shown for an episode, its label counts as assisted, even if you switch back to **Off**. The tool remembers this in `<label file>.exposure.jsonl`, next to the label file. Resetting the label file does not clear it. Give each annotator their own label file, or one person's exposure will mark another person's labels.

---

## Reading aids

Reading aids are neutral notes from an LLM. They live in `outputs/<run>/aids/`, apart from traces and labels. See the main [README.md](../README.md#reading-aids) for how to create them.

### What they contain

- **Summary**: what happens in each run of consecutive steps.
- **What changed**: a note for every tool result, and for new user messages.
- **Where information came from**: a step that uses information, and the earlier tool result it came from. A step with no link is not a sign of a problem. The LLM can miss links, and information from user messages is never linked.

### What the model sees

The model gets the goal and the steps: actions, tool arguments, observations, thoughts and state snapshots. It never gets the outcome, reward, correct answer or metadata.

The script refuses:

- files in `data/raw` or `data/private`, and label or pre-label files
- traces with a known reference field, such as `mistake_step`
- traces whose reasoning stops partway, because the cutoff can mark the failure step

It only knows the field names listed in `src/tracemark/aids/view.py`. Add the names used by each new dataset.

### How aids are checked

1. The structure must be right. Segments must cover every step, every tool result must have a note, and links must start at a tool result.
2. Label names and words that judge or hint are rejected. This includes everyday uses of words such as "state" and "error". Words about the agent's own thinking, such as "thought", are rejected too.
3. A second LLM call reads only the notes and flags any that judge, contrast or hint. It also flags notes that give the agent's own conclusions as facts.

There is one exception to the word rule. A note may quote an exact status or stage value from the trace, such as 'Not Started'. Values with a label or judging word, such as 'Failed', are still rejected.

A rejected aid is written again, up to three times in total. After that the trace has no aid. The checks reduce leaks. They cannot rule them out.

### What each label records

Each saved label has a `reading_aids` block:

| Key | Meaning |
|---|---|
| `setting` | `on` or `off` when the label was saved |
| `available` | True if a usable aid was on screen at the save |
| `shown` | True if the panel was ever on screen for this episode, even closed |
| `opened` | True if the annotator ever opened the panel for this episode |
| `aid_id`, `provenance` | Which aid it was, with its model and prompt version |
| `label_saved_before_opening` | True if a label was already saved when the aid was first opened |

`shown` and `opened` stay true after aids are turned off. The tool remembers them in `<label file>.aids_exposure.jsonl`. Give each annotator their own label file. Labels without this block are from older versions.

The `assistance` block covers pre-labels only. A label can be `blind` there and still have used reading aids.

To compare labels with and without aids, assign the setting by trace or by annotator. If annotators choose it themselves, the comparison is confounded. Also report how many traces have no aid, because those traces may differ from the rest.

---

## What to commit vs what to share

### Default in this repo

`outputs/` is listed in `.gitignore`, so **generated files under `outputs/` are not committed** unless someone force-adds them.

### Recommended for a small team

| Artifact | Commit to git? | Why |
|----------|----------------|-----|
| **This file (`LABELING.md`)** | Yes | Everyone knows the same steps. |
| **Golden parent manifest** (the single `*_balanced_n50_*.json` before split) | Optional but good | Reproducible definition of the 50 episodes; small JSON. |
| **Split manifests (`__part_a.json`, `__part_b.json`)** | Optional | Small; avoids ambiguity about which half is which. |
| **Filtered `normalized_golden_*.jsonl`** | Usually no | Large; regenerates in seconds from manifest + full `normalized.jsonl`. |
| **Label JSONL** | Optional / later | Merge policy is up to you; often kept until review then committed or exported. |

**Practical handoff without committing binaries:**

1. Commit **`LABELING.md`** (and optionally manifests under a tracked folder, e.g. `data/manifests/golden/`, if you want them in git).
2. **Share with your teammate** (Drive, Slack, ticket attachment): their **split manifest** (`__part_b.json` or whichever chunk they own) **or** the parent manifest plus an explicit line: “You label **part_b** (rows in the second half of `episodes`).”
3. Teammate places the JSON where they want, builds **their** filtered JSONL with `filter_normalized_by_manifest.py` (they need the same **full** `normalized.jsonl` locally, from the same raw run you used).

**If you do want everything in git:** copy the small manifest JSONs into `data/manifests/` (not ignored), commit those only; keep large JSONL out or use Git LFS.

---

## What your teammate runs (minimal)

They need the repo, venv, **your** full `normalized.jsonl` for that dataset (same normalization as yours), and **their** split manifest file.

Example for **CRMArena, part_b only**:

```bash
# one-time
cd tracemark && python -m venv .venv && source .venv/bin/activate
pip install -e .

# put crmarena_balanced_n50_seed42__part_b.json where they keep manifests, then:
python scripts/filter_normalized_by_manifest.py \
  --manifest path/to/crmarena_balanced_n50_seed42__part_b.json \
  --normalized path/to/crmarena_b2b_multi_o1/normalized.jsonl \
  --output path/to/crmarena_b2b_multi_o1/normalized_golden_part_b.jsonl

streamlit run scripts/annotation_ui.py
```

In the UI: Advanced override → `normalized_golden_part_b.jsonl` and a **dedicated** labels JSONL path.

They do **not** need to re-run `split_golden_manifest.py` unless they are regenerating the study from scratch.

---

## Quick reference: who labels what

| Chunk file suffix | Episodes | Typical use |
|-------------------|----------|-------------|
| `__part_a.json` | First half of the parent manifest’s `episodes` list | Chunk A |
| `__part_b.json` | Second half | Chunk B |

Agree out of band (chat, doc) which human uses **part_a** vs **part_b** for each dataset (CRMArena, Tau-bench, InterCode SQL, etc.). The JSON metadata field `split_chunk` records which file is which.

---

## Troubleshooting

- **Filter wrote fewer lines than expected:** some `episode_id`s in the manifest do not appear in your `normalized.jsonl`. Check that both came from the same run.
- **UI shows wrong or empty traces:** Confirm the filtered JSONL path and that `streamlit` was restarted after regenerating files.

For general UI behavior, see the main [README.md](../README.md).
