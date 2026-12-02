# General deprecation visibility (issue #703)

## Scope

Exclude deprecated methods and functions through shared agentdoc visibility using PEP 702 __deprecated__ metadata and explicit Sphinx deprecation directives. Preserve Python callability/warnings. This PR contains only the general discovery implementation, generic tests, and visibility documentation. ContextApi migration/removal is an independent PR; the requested context.render feature is dropped entirely.

## Plan

1. Keep shared visibility filtering and module namespace filtering, including descriptor and inherited override handling.
2. Keep generic tests for plain classes, agents, skills, sync/async/class/static methods, both deprecation signals, inheritance, metadata overrides, false positives, and Python compatibility.
3. Restore actor.py, context_builder.py, prompts-and-context.md, ContextApi, and its tests to pre-PR versions d568626c. Remove all preview functionality/supporting refactors and move context-specific cleanup to the second PR.
4. Verify the final diff is limited to agentdoc implementation, generic tests, visibility documentation, and this plan. Run agentdoc tests and Ruff. Obtain independent implementation review, commit, push, and update draft PR #706.

## Validation

Generic regressions failed before implementation. Previous independent plan and implementation reviews approved the shared policy. 684 agentdoc tests passed (2 skipped). Repository Ruff checks pass excluding pre-existing untracked .codex tooling. Existing Pyright diagnostics in unchanged portions of _structured.py reproduce against the baseline. Final scope independently reviewed and approved: only general visibility code, generic tests, visibility docs, and this plan remain.

Final isolated verification: 708 agentdoc/ContextApi tests passed (2 skipped), with all context-specific files byte-identical to the pre-PR baseline. Independent scope review approved; Ruff and diff checks passed.
