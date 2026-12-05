---
name: cadw-context
description: Load a compressed briefing of the CADW framework (OOC tabular data on Arrow). Use when the user starts a new CADW development session, asks about OOC guarantees/memory patterns/API design, or needs constitution compliance guidance for new code.
---

# cadw-context — Compressed framework briefing

**Type:** bundled skill
**Trigger:** Automatically loaded at session start. Provides a compressed briefing of the CADW framework — out-of-core tabular data engine on Apache Arrow.

## Purpose

Replace loading the full 1158-line `AI_CONSTITUTION.md` + 24 decision files with a ~150-line compressed briefing (~85% context window savings). The full documents remain the source of truth; this briefing is the session shortcut.

## How it works

When invoked, load `.gigacode/skills/cadw-context/briefing.md` and summarize the key points for the user's task. The briefing covers:

1. **OOC axes** — 4 dimensions (n, d, K, n_groups) with truth table
2. **6 postulates** — O(batch) RAM, base cases, no escape hatches, 3 primitives, guard before alloc, refuse-at-guard
3. **5 patterns** — Reduce, HashShuffle, SpillBuffer, chunked-strided, two-path
4. **R1-R7 hard requirements** — RAM formula, always-process, clean refuse, verified-by-measurement
5. **Document hierarchy** — T1-T5 tiers and conflict resolution
6. **Column-efficient writes** — v0.9.271 hardlink + partial rewrite

## When to use

- New session starts with CADW development
- User asks about OOC guarantees, memory patterns, or API design
- Implementing new models, dataframe methods, or pipeline steps
- Reviewing code for constitution compliance

## Loading the briefing

```
skill: "cadw-context"
```

The agent should read `briefing.md` and apply the principles to the user's task.
