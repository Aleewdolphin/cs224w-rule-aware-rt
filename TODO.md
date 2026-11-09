# To-dos

Open work items. Add your name when you pick one up; delete it (or move it to "Done") when its PR merges.

## Open

- [ ] **Per-issue queries + rank fusion for multi-issue PRs** (owner: unassigned)
  About 20–28% of PRs link several issues (a few link 10–25). We currently join their texts into one query (`pr_issue_text`, notebook 01 cell 8), which dilutes each issue under TF-IDF. Instead: one query row per issue, then fuse the rankings per PR with RRF, CombSUM, CombMAX or round-robin. Compare against join on all repos, overall and on multi-issue PRs only. Needs changes to the text baseline (section 4) and the RelBench export. Also decide whether to cap or exclude PRs that link more than about 5 issues.
