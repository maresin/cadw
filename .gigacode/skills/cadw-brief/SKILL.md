---
name: cadw-brief
description: Save a structured session brief for cross-session context recovery. Use when the user says "save brief", "end session", "save context", or at natural conversation end.
---

# cadw-brief — Save session context at end of session

**Type:** bundled skill
**Trigger:** When the user says "save brief", "end session", "save context", or at natural session end.

## Purpose

Save a structured session brief to `docs/briefs/` for context recovery in future sessions. The brief captures:
- What was done (changes, commits)
- What was decided (rationale, alternatives considered)
- What's open (debt, TODOs, L-level limitations)
- What's next (next step, blocked items)

## Usage

```
skill: "cadw-brief"
```

When invoked, the agent should:
1. Read recent git history (`git log -10 --oneline`)
2. Read recent file changes (`git diff --stat HEAD~1`)
3. Compile a structured brief
4. Save to `docs/briefs/SESSION_YYYYMMDD_HHMM.md`
5. Update `docs/briefs/index.md`

## Brief format

See `brief_template.md` for the exact structure.

## When to use

- User explicitly says "save brief" or "end session"
- Natural conversation end (user says "thanks", "bye", "see you later")
- After completing a significant task (multi-file change, commit)
- Before switching to a different task/topic

## Where to save

All briefs go to `docs/briefs/` (tracked in git, not private).
