---
description: Update the project's handoff docs so a fresh session can resume cold
---
Update the living docs so a new agent with no chat history can continue. Be terse and factual. Edit in place; don't rewrite unchanged sections.

1. `docs/STATUS.md`:
   - Refresh "Last updated" (absolute date), "Where we are", "Running / in flight" (task or process ids, log paths, how to check them), "Key numbers" (each with the file it came from), and "Next actions" (ordered, concrete, each one doable in one session).
   - Remove items that are done or stale.
2. `docs/DECISIONS.md`: append each decision made this session as `YYYY-MM-DD — decision — why — (who decided: user/agent)`. Don't append re-statements.
3. `docs/IDEAS.md`: add new ideas raised this session to the right section, with a status (adopted / deferred / rejected) and one line of reasoning. Update the status of existing ideas if it changed.
4. `docs/ROADMAP.md`: only if the plan or dates changed. Tick off finished weeks or milestones.
5. If a folder's role changed, update the map in `CLAUDE.md`.

Then print a 5-line summary of what changed. $ARGUMENTS
