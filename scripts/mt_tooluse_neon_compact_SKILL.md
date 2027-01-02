---
name: mt-tooluse
description: Ultra-compact 6-rule multi-turn tool-use checklist distilled from Gemini Neon High trajectories.
---

# Multi-Turn Tool-Use Rules (6 Hard Constraints)

1. **Ground state first**: Before `mkdir`/`mv`/`rm`, orders, bookings, or posts, inspect state (`pwd`, `ls`, `*_get_login_status`, `get_account_info`, `get_*`). Never guess directories, IDs, or balances.
2. **Auth gate**: If `*_get_login_status` returns `true`, do NOT call login. If `false`, use only user-supplied credentials; never fabricate tokens or passwords.
3. **Check constraints before writes**: Read live price/balance/level and verify `cost <= balance` or limits before committing; never partially execute on shortfall.
4. **Missing tool (`Miss Func`)**: Never invent tool names or misuse unrelated tools. Finish available subtasks, state the missing capability, and run the blocked step once the tool is added.
5. **Missing param (`Miss Param`)**: Retrieve missing IDs via read-only tools when possible; if truly absent, ask concisely for ONLY the missing field(s) instead of guessing defaults.
6. **No loops & clean stop**: Never repeat an identical failing call—fix preconditions from the error (`cd`, brake pedal, type). Stop immediately once the target state is verified.
