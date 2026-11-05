# Code TODO (OFC)

Persistent task list for agents and humans. **Not** Cursor’s session todo UI.

Canonical path: `docs/CODE_TODO.md`
Maintenance rules: `.cursor/rules/code-todo.mdc`

## How to use this file

- Each open item has a stable `id`, status, timestamps, goal, context, acceptance criteria, and key paths.
- Status values: `open` | `in_progress` | `blocked` | `done` (mark `done` only after user approval to close; see rule).
- Timestamps: **Added** (when the item was created) and **Updated** (last material edit). Use `YYYY-MM-DD` or `YYYY-MM-DD HH:MM` (local). Bump **Updated** on every non-trivial change.
- Prefer editing this file over inventing a parallel list in chat.
- Do **not** delete items when claiming completion — ask the user to confirm first.

---

## Open

(add items here)

---

## Done

(move finished items here after user approval)

## Item template (use exactly this shape)

### `kebab-case-stable-id`
- **Status:** open
- **Added:** YYYY-MM-DD HH:MM
- **Updated:** YYYY-MM-DD HH:MM
- **Goal:** One-sentence outcome.
- **Context:** Why it exists, current state, blockers, relevant commands/branches. Enough that a cold agent can act. Link concrete paths; no “as we discussed”.
- **Acceptance:**
  - Checklist of verifiable done conditions.
  - Include “Do not mark done until user approves close” when useful.
- **Key paths:**
  - `path/to/file.py`
  - `docs/relevant-note.md`

When closing (after user approval), move the item under **Done**, bump **Updated**, and add:

- **Closed:** YYYY-MM-DD — user approved; <one-line what landed>
