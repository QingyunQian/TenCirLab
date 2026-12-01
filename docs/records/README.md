# Records

TenCirLab is maintained without human review, so its history has to be readable afterwards: why a paper was chosen, what a review found and how each finding was handled, why a component looks the way it does. These records are that history. They are written by the agents as part of the work, not after it, and are published on the website.

## Layout

```
docs/records/
├── README.md
├── decisions/      NNNN-short-title.md   lasting design decisions
├── changes/        YYYY/NNNN-short-title.md   one per merged pull request
└── journal/        YYYY-Www.md           one per week
```

Numbers are sequential within each folder and never reused.

## Change Records

Every merged pull request adds one change record, in the same pull request, named after the pull request number. It is the durable copy of what happened; the pull request on GitHub links to it.

```markdown
---
pr: 42
date: 2026-12-08
kind: reproduction        # reproduction | component | refactor | fix | migration | docs
reproductions: [2026_blurred_tvmc]
components: [tencirlab.nqs]
---

# Blurred-sampling tVMC, Figure 5

## Plan
What the work needed, and for each unit whether it reused a component,
added or changed one, or hit an upstream gap.

## Decisions
Choices made during development and why: scale, method, interface shape,
alternatives that were tried and dropped.

## Review
| Finding | Disposition | Note |
|---|---|---|
| Sampler recompiles each step | Fixed | Moved kernel to module level |
| No check for negative sample count | Declined | Not on the main path |
| Comparison with paper Table II missing | Deferred | #57 |

## Outcome
Status against the paper, line count, runtime per scale, upstream gaps found.
```

Keep it short. A small fix can have a three-line record.

## Decisions

Write a decision record when a choice has lasting consequences: adding a dependency, a significant restructuring of the package, a change to a rule in the documents, or a choice between designs that later work will build on. Give the context, the decision, the alternatives, and the consequences in a few paragraphs. When a later decision replaces an earlier one, mark the old record as superseded with a link; do not delete it.

## Journal

Each week the gardener run writes one entry: reproductions merged or blocked, component changes, size and reuse trends, CI health, upstream pull requests, usage against the budget, and anything the owner should know. It links to the change records and decisions of that week.

## What Is Not Recorded Here

- Lessons that should change how agents work go to `.agents/memory/`.
- Discussion with contributors stays on GitHub.
