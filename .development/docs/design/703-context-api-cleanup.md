# Remove legacy ContextApi helpers (issue #703)

## Scope

This PR is independent of the general agentdoc deprecation-filtering PR. Migrate codebase callers and prompt guidance to the current ContextApi, then remove ContextApi.set_dynamic, set_static, disable, and enable. Keep the internal ContextManager APIs, DynamicContext compatibility, and unrelated deprecated APIs. Do not add context.render.

## Changes

1. Delete the four deprecated public wrappers and their unused _MISSING sentinel in src/nooa/runtime/context.py. Refresh its examples using context.set(expr=...) or Context assignments.
2. Migrate the ARC agent's single set_dynamic call to context.set(expr=...). Rewrite both capability scorer prompt configurations to recommend the same current API. Replace deprecated recommendations in formatter descriptions, Context/DynamicContext docstrings, exception examples, context_manager examples/error messages, and the cached-renderer test comment. The legacy skill table must stop claiming removed wrappers still work; retain only the still-supported DynamicContext spelling note.
3. Update tests/runtime/test_context_api.py: replace helper-specific tests with current expression/prefix set() behavior and argument validation tests; migrate getitem/protection tests. Add coverage that None removes a user definition and assignment restores it, with prefix/cache semantics as appropriate.
4. Update context integration tests: suppress keys by assigning None; restore protected self explicitly with Context(expr="doc(type(self))", prefix=True), preserving protected status and cache placement. Update snapshot test suppression. Migrate three runtime coverage expression calls using context.set(expr=...). Preserve current ContextManager-specific tests.
5. Check for remaining public helper calls/recommendations across tracked code, prompts, documentation, and notebooks. Keep intentional internal ContextManager calls. Add a concise removal/migration note to documentation if the repo's changelog structure supports it. Verify no preview API or general visibility changes enter this diff.

## Verification

Run current ContextApi, context integration/builder/recovery, actor coverage, metaclass and snapshot tests, then broader runtime/context-block checks if warranted. Parse both changed YAML configs. Run Ruff lint/format and diff checks on changed files. Verify imports use this worktree's src (reuse the prepared dev environment without dependency edits). Obtain independent plan and implementation reviews. Commit/push the dedicated branch and open a draft PR against main with the breaking API removal explicit and #703 referenced.


## Review and verification

Plan independently approved. Focused 182 tests and broad 2,815 tests passed (2 skipped, 85 deselected) against this worktree, with no dependency on the general visibility PR. Both capability YAML files parse and recommend context.set(expr=...). Full repository Ruff lint/format checks pass. First implementation review found one stale compatibility claim in skills/nooa-context-and-state/SKILL.md; corrected it, clarified suppression/restoration guidance, and removed remaining public-helper shorthand recommendations from renderer documentation. Final independent review approved with no required fixes remaining.
