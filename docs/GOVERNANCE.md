# Governance & Maintainer Guide

This repo uses a portable **Agent Governance Kit** configured by [`.github/agent-governance.json`](../.github/agent-governance.json). It requires no custom GitHub App. The claim workflow also uses scheduled recovery because GitHub may replace pending concurrency-group runs.

## 1. Milestone Lifecycle & Pre-Seeded Stages

1. **Upfront Pre-Seeding:** All planned milestones (`v0.2-core-engine-filters`, `v0.3-pressure-symbols`, `v0.4-mca-inspect`, `v0.5-diff-ci-gates`) have their issues created upfront with `scope:approved`:
   - Active milestone issues are labeled `ready` (workers claim these).
   - Future milestone issues are labeled `planned` (invisible to workers; summarized in the Roadmap's *Upcoming Stages* section).
2. **Active Sprint (Autonomous):**
   - `claim-command.yml` serializes `/claim`, `/claim-review`, `/claim-fix`, `/unclaim`, and `/force-unclaim` with **renewable leases** (2h implement/fix, 45m review). Expired leases are lazily taken over by the next `/claim`; periodic recovery processes commands that missed their original workflow run. Wait for the matching bot grant before starting work.
   - `roadmap-sync.yml` refreshes the pinned `Roadmap` issue on every issue/PR/milestone event.
   - `issue-lint.yml` quarantines any newly opened issue lacking `scope:approved` into un-milestoned `backlog` so active milestone scope stays frozen.
   - `auto-merge.yml` merges `agent-verified` PRs one-by-one after verifying independent `Session` PASS and green CI (`verify`, `pr-check`) for the current head. A behind-main PR, invalidated approval, or missing/failed required CI with no pending workflow returns to `changes-requested` with a fix assignment; a worker synchronizes and pushes, replaces the PR body's commit-bound readiness evidence, and obtains new independent verification. The bot does not update branches itself because its token can suppress PR CI events. Every eligible merge-queue run sweeps the verified queue, including after a bot merge. Any `Non-blocking notes:` from the verifier comment are automatically collected as checkboxes in the single `Backlog: Deferred Polish & Verifier Notes` issue for post-MVP triage. Matching release commands remain valid after merge or closure.
3. **Protected Paths:** Any PR touching paths in `protected_paths` (aligned with `.github/CODEOWNERS`, including `Cargo.toml`, governance, tooling and validation policies) is automatically labeled `needs-human` and paused for manual maintainer merge. Independent PASS evidence and successful checks remain necessary. Verifier comments must originate from a trusted reviewer and correspond to that reviewer's ClaimBot grant for the PR revision; arbitrary public comments do not authorize a merge.
4. **Stage Completion & Delta Transition:**
   - When open `ready` issues and open PRs in the active milestone hit `0`, `roadmap-sync.yml` flips `Stage Gate` to `awaiting-human-review` (pausing workers) and opens `[Stage Review] <milestone>`.
   - Smoke-check `main` locally (`python scripts/ci.py all`).
   - If the completed stage altered paths/APIs affecting pre-seeded next-stage issues, run one short delta-reconcile prompt editing *only* the affected `planned` issues (skip if unchanged).
   - Advance the stage with one command (closes the old Stage Review & milestone, promotes `planned` -> `ready`, and **repurposes the single pinned Roadmap issue in-place** so you never have to re-pin):
     ```sh
     python -m scripts.gh_ci.stage_advance --from v0.2-core-engine-filters --to v0.3-pressure-symbols
     ```
   - Update `GOALS.md` active milestone & `HANDOFF.md` snapshot, commit to `main`, and workers immediately resume on the next stage.

## 2. Porting This Kit to a New Repository

**Performance policy:** the default and maximum relative regression margin for B A A B is 5% of the baseline median. A change passes as `within-margin` when its upper 95% Wilcoxon confidence bound is at or below that margin; a confidently faster or negligible result also passes. The absolute 0.05 ms floor remains part of the stricter `negligible` classification, not a separate veto on a bounded relative regression. An interval crossing the margin is `inconclusive` and requires more evidence; an interval wholly above it is `slower` and requires the human `perf-override-approved` label. A zero baseline permits no positive regression. Benchmarks may tighten but not widen the margin. CI independently recomputes the verdict from unchanged raw blocks and requires evidence for the exact head and merge base. Existing absolute performance targets, functional gates, and maintainer review of protected policy changes remain in force.

Copy these files into any new repository and edit only `.github/agent-governance.json` + `AGENTS.md`:
- `.github/agent-governance.json`
- `.github/pull_request_template.md`
- `.github/workflows/{claim-command,roadmap-sync,auto-merge,issue-lint,pr-check,pr-labels}.yml`
- `scripts/gh_ci/{config,claim_command,roadmap_sync,auto_merge,issue_lint,stage_advance,pr_check,pr_labels,diff_size}.py`

Before enabling the claim sweep in a repository with historical agent commands, migrate their terminal receipts or establish a reviewed cutoff. This repository's initial activation has no historical claim commands to replay.
