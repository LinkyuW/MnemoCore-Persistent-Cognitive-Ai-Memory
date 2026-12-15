# Onboarding — operating guide (for AI agents and operators)

**Audience:** an AI assistant setting up MnemoCore for a person or team.
**Entry point:** `mnemocore-v3 onboard --answers <file|-> [--apply]`
**Module:** `mnemocore.onboarding`
**Default:** dry-run. Nothing is written without `--apply`.

---

## 0. What onboarding does

Three steps, in this order:

1. **Ask** a small, fixed set of questions (project, stack, conventions,
   preferences, optional seed facts).
2. **Plan** the writes offline: which pinned core blocks change, which seed facts
   are new, what is already true and therefore skipped.
3. **Apply** only after a human approves: upsert pinned blocks, remember seed
   facts, then verify the audit chain.

Onboarding writes **two kinds of things only**: pinned blocks (`project-profile`,
`engineering-conventions`, `assistant-preferences`) and seed memories as `fact`.
It never erases, never supersedes, never touches other scopes, and never enables
dreaming.

---

## 1. Answers document

JSON, strict schema. Unknown keys are **refused** (no silent typos).

```json
{
  "schema_version": 1,
  "project_name": "Acme Billing",
  "stack": ["python 3.12", "fastapi", "sqlite"],
  "conventions": [
    "ruff check and ruff format, max line length 88",
    "no new third-party dependencies",
    "tests live under tests/ and must pass before a commit"
  ],
  "preferences": [
    "answer in Swedish",
    "short replies, no preamble"
  ],
  "seed_facts": [
    "Deploys happen Fridays 14:00 CET via the release workflow"
  ],
  "read_only_blocks": false
}
```

| Field | Required | Limits | Notes |
|---|---|---|---|
| `project_name` | yes | ≤ 120 chars | becomes the first line of `project-profile` |
| `stack` | no | ≤ 24 items × 300 chars | rendered as bullets |
| `conventions` | no | ≤ 24 items × 300 chars | omitted block if empty |
| `preferences` | no | ≤ 24 items × 300 chars | tone/language of the assistant |
| `seed_facts` | no | ≤ 12 items × 300 chars | remembered as `fact`, deduplicated |
| `read_only_blocks` | no | bool | locks the blocks after creation |
| `schema_version` | no | `1` | rejected if different |

**Refused by the secret scanner:** anything matching credential patterns
(API keys, tokens, private keys, `password=…`). Onboarding is exactly where
people paste secrets, so this is a hard refusal, not a warning.

---

## 2. The blocks it writes

| Label | Source | Char limit |
|---|---|---|
| `project-profile` | `project_name` + `stack` | 1200 |
| `engineering-conventions` | `conventions` | 2000 |
| `assistant-preferences` | `preferences` | 1200 |

Blocks are *always in context*, so keep them short and durable. Do not put task
state, TODOs, or transcripts there.

---

## 3. Procedure (follow exactly)

1. **Ask, don't assume.** Collect answers from the user. Never invent stack,
   conventions, or preferences. If they decline to answer, use fewer fields.
2. **Write the answers to a file** (or pipe via `-`). Keep it out of the repo if
   it contains anything personal.
3. **Plan:**
   ```bash
   mnemocore-v3 onboard --db ./memory.db --answers answers.json --json
   ```
   Report `plan.writes`, `plan.steps[].target`, `plan.skipped`, `plan.warnings`.
4. **Get approval** for the exact step list. If the user asks for changes, edit
   the answers and re-plan; planning is free and idempotent.
5. **Apply:**
   ```bash
   mnemocore-v3 onboard --db ./memory.db --answers answers.json --apply --json
   ```
   Check `receipt.applied_count` and `verification.valid === true`.
6. **Report** what is now pinned, what was skipped as already true, and the chain
   head. Do not re-run with different content "to be safe".
7. **Hand over**: point the user at `dream` (planning is offline) and at
   `docs/DREAM.md` if they want consolidation later.

Re-running onboarding is safe: unchanged blocks and already-remembered facts are
reported as `skipped` with a reason, and the store is left untouched.

---

## 4. CLI reference

```bash
mnemocore-v3 onboard --db ./memory.db --answers answers.json           # plan (dry-run)
mnemocore-v3 onboard --db ./memory.db --answers answers.json --apply   # write
cat answers.json | mnemocore-v3 onboard --db ./memory.db --answers -   # stdin
```

JSON output shape:

```json
{
  "scope": {"tenant_id": "acme", "user_id": "u1", "agent_id": "ops-bot", "project_id": null, "session_id": null, "scope_key": "tenant=acme|user=u1|agent=ops-bot"},
  "answers": {
    "schema_version": 1,
    "project_name": "Acme Billing",
    "stack": ["python 3.12"],
    "conventions": [],
    "preferences": [],
    "seed_facts": [],
    "read_only_blocks": false
  },
  "applied": false,
  "plan": {
    "schema_version": 1,
    "writes": 1,
    "steps": [
      {
        "action": "set_block",
        "target": "project-profile",
        "reason": "block is missing",
        "payload": {
          "value": "Project: Acme Billing\nStack:\n- python 3.12",
          "description": "Project name and stack, so every session starts oriented.",
          "char_limit": 1200,
          "read_only": false
        }
      }
    ],
    "skipped": [],
    "warnings": []
  },
  "receipt": null,
  "verification": null,
  "commitments": null
}
```

`--apply` fills `receipt` (`applied[]`, `applied_count`), `verification`
(`valid`, `entry_count`, `head_hash`), and `commitments` (`valid`,
`checked_count`, `mismatched_ids`, `missing_ids`, `unanchored_ids`), and exits
`1` if either chain or commitment verification fails.

---

## 5. Python API

```python
from mnemocore.agent_memory import MemoryKind
from mnemocore.onboarding import (
    OnboardingAnswers, plan_onboarding, apply_onboarding, render_block_values,
)

answers = OnboardingAnswers.from_mapping(doc)          # strict validation + secret scan
plan = plan_onboarding(
    answers,
    existing_blocks=memory.list_blocks(),
    existing_contents=[r.content for r in memory.list(limit=500)],
    caller_agent_id=scope.agent_id,
)
receipt = apply_onboarding(
    plan,
    upsert_block=lambda label, value, **kw: memory.upsert_block(
        label, value, caller_agent_id=scope.agent_id, **kw
    ),
    remember=lambda text: memory.remember(text, kind=MemoryKind.FACT),
)
```

`plan_onboarding` accepts `MemoryBlock` instances or mappings with
`label`/`value` (and optional `read_only`/`owner_agent_id`). `apply_onboarding`
takes callables, so it never imports the client and is fully testable offline.

---

## 6. What never to store

- Credentials, tokens, connection strings with passwords (refused automatically).
- Personal data that is not needed for the assistant to work.
- Task state, TODOs, or transcripts (they belong in memories, not pinned blocks).
- Anything the user asked to keep out of memory — onboarding is not a back door.

---

## 7. Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| `unknown answers keys: …` | typo in the JSON | remove the key; the schema is closed |
| `project_name must not be blank` | empty value | ask the user |
| `… was rejected by the secret scanner` | a credential slipped in | remove it; never store secrets |
| `… accepts at most N items` / `exceeds char_limit` | too much content | condense to durable rules |
| `skipped (read_only)` | blocks were locked earlier | ask before unlocking; do not force |
| `verification.valid == false` | store integrity issue | stop, report, do not continue writing |

---

## 8. Checklist before you say "onboarded"

- [ ] answers came from the user, not from guesses
- [ ] plan reviewed with the user (step list + skipped list)
- [ ] `--apply` run only after approval
- [ ] `receipt.applied_count` matches the approved steps
- [ ] `verification.valid` is `true`
- [ ] secrets scanner passed (no credentials anywhere)
- [ ] user told what is now pinned and how to change it (`blocks set`)
