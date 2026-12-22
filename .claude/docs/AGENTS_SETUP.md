# Subagent Setup — the main session designs and reviews, Sonnet implements

How the main Claude Code session (usually Opus) works with Sonnet 5.6 subagents. The rules themselves
are in `CLAUDE.md`, "Orchestration model"; if this file disagrees, `CLAUDE.md` wins.

---

## The model

- **Main session** — architect and reviewer. Decides design, writes specs, reviews and verifies everything a subagent returns, reads results, explains things to you. Makes small fixes directly.
- **Subagents (Claude Sonnet 5.6)** — writers. Each gets a precise spec, works in its own context window, returns a report that the main session checks.

| Agent | Effort | When it runs |
|---|---|---|
| `py-implementer` | high | A new module or a substantial refactor |
| `docs-writer` | medium | Docstrings, README, experiment rows |

There is no review or test agent. The main session does both, using `REVIEW_CHECKLIST.md`.

The effort levels are starting points, not measured results. Raise or lower one if you see an agent under- or over-working.

---

## Files to install

Copy the `.claude/` folder to your repository root:

```
neurovision-x/
├── CLAUDE.md
└── .claude/
    ├── settings.json
    └── agents/
        ├── py-implementer.md
        └── docs-writer.md
```

`.claude/` starts with a dot, so it's hidden in Finder — press <kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>.</kbd> to see it. Commit the whole folder to git; these definitions are part of the project.

The agent files are the source of truth for what each agent does.

---

## Two ways the model gets set, and why both

**1. `model: sonnet` in each agent's frontmatter.** The documented per-agent setting. The alias follows the current Sonnet, so a new release needs no edit here.

**2. `CLAUDE_CODE_SUBAGENT_MODEL: "sonnet"` in `.claude/settings.json`.** The environment variable sits at the top of the resolution order — above the per-invocation parameter and above frontmatter — so it forces every subagent onto Sonnet regardless of what anything else says. `sonnet` is an alias for the current Sonnet; on 2026-12-22 it resolved to `claude-sonnet-5-6`.

Belt and braces. There have been reports of frontmatter `model` being ignored in some versions, and the env var is the setting that cannot be missed.

**The trade-off:** because the env var wins over everything, you can no longer route an individual agent to a cheaper model. If you later want a Haiku agent for bulk search, delete the env var from `settings.json` and rely on frontmatter alone.

---

## Starting a session

```bash
cd neurovision-x
claude --model opus
```

Then confirm it took:

```
/model
```

should report Opus for the main conversation. To verify delegation works:

```
Use the docs-writer subagent to list the undocumented public functions in src/neurovision/utils/seed.py. Change nothing.
```

Check the task panel below the prompt — the subagent row should show Sonnet. If Claude Code says it can't find the agent, restart it: a running session doesn't detect a `.claude/agents/` directory that didn't exist when it started.

---

## Invoking agents

| How | When |
|---|---|
| Say nothing | Claude delegates on its own based on each agent's `description` |
| Name it in prose — *"have py-implementer build this"* | You want it delegated but trust Claude's framing |
| `@agent-py-implementer` | You want to guarantee that specific agent runs |

Your full message always goes to the main session, which writes the subagent's task prompt. The @-mention picks *which* agent, not *what* it's told — so you still describe the task in your own words.

---

## What must stay in the main session

Delegation is a cost optimization, not a division of intellectual labor. Keep these in the main session:

- **Review and verification of delegated work:** read the whole diff, run the tests and lint, spot-check numbers by hand, try the edge cases
- Architectural and research decisions
- Interpreting loss curves, metrics, ablation tables, failure cases
- Writing the specs the subagents implement
- Statistical claims and anything that goes in the paper
- **Explaining delegated code back to you** — you're learning this material, and code you don't understand is a liability regardless of which model wrote it

If the main session starts writing whole modules directly, remind it: *"delegate that to py-implementer with a spec."*

---

## Things worth knowing

**Subagents load CLAUDE.md.** Every custom subagent gets the full CLAUDE.md hierarchy, so your hard constraints reach them automatically. The built-in Explore and Plan agents are the exception — they skip it for speed.

**Subagents don't see your conversation.** Each starts with a fresh context containing only its system prompt, CLAUDE.md, and the task message the main session writes. Anything from your discussion that matters must be restated in the spec. This is the single most common reason a delegation comes back wrong.

**Subagents run in the background by default.** They work while you keep talking to the main session. Background agents have a reduced tool set, though the ones defined here stay within it. Press <kbd>Ctrl</kbd>+<kbd>B</kbd> to background a foreground task, and `/tasks` to see what's running.

**You can resume a subagent.** Ask the main session to continue a previous agent's work and it keeps its full history rather than starting over — useful when a module needs a second pass.

**Nesting is allowed.** A subagent can spawn its own, a few layers deep. You won't need this; if implementation starts spawning implementation, the spec was too big.

---

## The loop in practice

```
You:    "Implement the checkpoint module."

Main:   Decides what state must be saved and why, states the trade-off on
        file size vs. completeness, writes a spec: file path, function
        signatures, the exact keys in the checkpoint dict, the resume test.

Sonnet: py-implementer writes training/checkpoint.py and tests/test_checkpoint.py,
        runs pytest and ruff, returns a report.

Main:   Reads the diff against the spec, runs the tests and ruff itself, and finds
        that the RNG state for numpy isn't restored. Fixes it, or re-delegates if
        the spec was wrong.

Main:   Explains to you what a checkpoint actually
        contains and why a half-restored one silently corrupts a training run.
```

Your job in that loop is the first line and the last — deciding what to build, and understanding what came back.
