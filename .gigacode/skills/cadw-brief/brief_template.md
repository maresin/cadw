# Session Brief Template

Save to: `docs/briefs/SESSION_YYYYMMDD_HHMM.md`

Update index: `docs/briefs/index.md`

---

# Session Brief — YYYY-MM-DD HH:MM

**Session ID:** `SESSION_YYYYMMDD_HHMM`  
**Duration:** <estimated>  
**Tasks completed:** <count>

---

## State Snapshot

### Primary Request & Intent
<What the user asked for, in order>

### Key Technical Concepts
<Bullet list of concepts, patterns, architectures discussed>

### Files & Code Sections
| File | Action | Summary |
|------|--------|---------|
| `path/to/file.py` | create/write | What changed and why |

### Errors & Fixes
| Error | Cause | Fix |
|-------|-------|-----|
| Description | Root cause | Solution |

### Problem Solving
<Bullet list of discoveries, patterns identified, solutions found>

---

## User Messages

1. "<user message 1>"
2. "<user message 2>"
3. ...

---

## Pending Tasks

- [ ] <task description> — priority, estimated effort
- [ ] <task description> — blocked by: <item>

---

## Current Work

<What was being worked on when the brief was saved>

---

## Next Step

<What the user or agent should do next>

---

## Decisions Made

| Decision | Rationale | Alternatives considered |
|----------|-----------|------------------------|
| <what> | <why> | <what else> |

---

## Open Questions

- <question 1>
- <question 2>

---

## Limitations (L-level)

- L1: <minor, no impact on correctness>
- L2: <suboptimal but works>
- L3: <known debt, planned fix>
- L4: <significant limitation, blocks some use cases>
- L5: <critical, must fix before production>

Example:
- L11: shift/diff/ffill/rename/select/dropna still full rewrite (planned v0.9.272+)

---

## Commits Made

| Hash | Message | Files |
|------|---------|-------|
| `abc1234` | v0.9.X: <description> | N files, +X lines, -Y lines |

---

## Test Results

- <test command>: <result> (<count> passed, <count> failed)
- <gate command>: <result>
