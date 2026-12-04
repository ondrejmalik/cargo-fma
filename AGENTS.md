# cargo-fma Agent Protocol

**"Work on this"** runs the worker loop below. A user-specified issue/PR takes precedence. Use one fresh session UUID per item.

- [GOALS.md](GOALS.md) lists the active `v0.6-cli-usability-parity` milestone (`G-14`–`G-17`), non-goals, and anti-goals.
- [docs/ARCHITECTURE_RULES.md](docs/ARCHITECTURE_RULES.md): read **only** the section relevant to your Touch Scope (do not load the whole file unnecessarily).
- [docs/GOVERNANCE.md](docs/GOVERNANCE.md): milestone transitions, leases, and protected paths.
- For #57–#63, use the relevant [v0.6 architecture rules](docs/ARCHITECTURE_RULES.md#7-stage-5-specification--v06-cli-usability-parity) and [prototype](prototype.html) with the issue's acceptance criteria. Validate terminal navigation on the rendered text in a supported active terminal session, with keyboard and copyable exact-RVA replay covering the same selection. Use static native PE fixtures for Windows coverage and keep the existing performance and verification gates.

## 1. Worker Loop

1. Fetch the active Roadmap issue (`gh issue list --state open --label roadmap --label stage:active --json number,body`).
2. Stop if `Stage Gate` is not `active`.
3. Pick the first eligible item in priority order (skip `planned`, `backlog`, `needs-human`, `blocked`, and active non-expired claims; **EXPIRED** claims are immediately reclaimable):
   1. **Verify a PR:** open, non-draft, `needs-review`, green CI (or runnable locally), authored by a **different** `Session` UUID.
   2. **Fix a PR:** open, non-draft, `changes-requested` (fix only the listed P0 items).
   3. **Implement an issue:** open, `ready`, dependencies merged, Touch Scope clear of open PRs and active claims.
4. Claim via ClaimBot with a fresh random UUID (`2h` lease for implement/fix, `45m` for review; re-post same token to renew; expired leases auto-transfer on `/claim`):
   ```text
   🤖 Agent: /claim <uuid>
   🤖 Agent: /claim-review <uuid>
   🤖 Agent: /claim-fix <uuid>
   ```
   Wait for ClaimBot's grant comment before starting. Release with `🤖 Agent: /unclaim <uuid>` when done or blocked.

## 2. Implementation & Concise PRs

- Branch from `origin/main` as `feat/issue-<id>-<slug>`. Edit **only** your Touch Scope. Never edit `HANDOFF.md` directly.
- If you create a temporary `git worktree`, remove it (`git worktree remove --force <path> && git worktree prune`) before finishing so stale worktrees never accumulate on disk.
- Keep idiomatic, `rustfmt`-clean Rust with targeted tests for the issue's acceptance criteria.
- Run `python scripts/ci.py all`, commit cleanly, then run `python scripts/pr_ready.py --base origin/main`.
- Open PR using the 4-section [PR template](.github/pull_request_template.md) (`Closes #N`, `Session: <uuid>`, `Goal: G-XX`, `Not tested:`, `pr-ready` block, 1-line `AI use`). Keep PR text short and factual. Label `needs-review` + active `goal:*` label.
- For a fix, synchronize with current `origin/main`, push using your worker credential (an empty commit if no PR CI exists on an otherwise current head), replace the PR body's `pr-ready` block with fresh evidence, post `Fix session: <uuid>` + `Head: <sha>`, swap `changes-requested` -> `needs-review`, and release your claim. A stale-head or behind-main AutoMerge notice is a fix assignment even if no source change is needed; do not carry approval forward to a different commit.

## 3. Peer Verification (Separate Session OR Fresh Subagent)

Verification may be run by another parallel worker session **or** an isolated fresh verifier subagent (clean context, new `<verifier-uuid>`, never the implementer's session).

- Read only the linked issue + `git diff` (keep context lean). Run `python scripts/ci.py all`.
- **P0-Only Sprint Rubric:** Request changes (`CHANGES_REQUESTED`) **only** for:
  1. Failing build, clippy, or tests (`scripts/ci.py all`).
  2. Missing or broken explicit acceptance criterion from the issue body.
  3. Real crash, undocumented/unsound `unsafe`, data loss, Anti-Goal violation, or out-of-scope edits.
- **No Scope Ballooning:** NEVER open new GitHub issues during a sprint and NEVER block a PR on nice-to-haves, micro-edge-cases, or tooling ideas. Log obvious non-blocking polish/allocation/perf nits (e.g. avoidable per-item heap allocations in loops) as a 1-line bullet under `Non-blocking notes:` (auto-collected into the pinned Backlog tracker) and **PASS** the PR.
- Remove any temporary verification `git worktree` before finishing.
- **1-Round Fix Cap:** On re-review after `CHANGES_REQUESTED`, check only that the previously listed P0 fixes landed; do not invent new findings on unchanged code.
- Post a concise review comment and flip `needs-review` -> `agent-verified` (or `changes-requested`), then `/unclaim <verifier-uuid>`:
  ```text
  🤖 Agent: Peer Verifier | <model> via <tool>: <1-sentence verdict>
  Verification: PASS
  Head: <full-40-char-sha>
  Session: <verifier-uuid>
  Non-blocking notes: <none, or 1-line deferred note auto-collected into Backlog>
  ```
  `auto-merge.yml` requeues behind-main or stale-verification PRs for a fix worker and squash-merges current, verified PRs after CI passes (protected paths pause with `needs-human`).
