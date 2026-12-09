# 0015. Attribute single-paper component code when reviewing extraction

Date: 2026-12-09. Status: accepted in this change.

Counting only the reproduction's lines can make moving a solver into the package look like a
reduction in paper-specific code. Issue #94 proposed either allowing additional paper-local
solver files or retaining the flat reproduction layout and reviewing the boundary at extraction.

Keep the flat layout and the existing `budget_note` above 400 counted lines. Extract when two
papers need the operation, or when a small first-use primitive already has a clear general
interface and an independent test. A solver that encodes a single paper's choices stays in that
paper's `main.py`. This preserves one computation entry point and permits a useful primitive
to have a first caller.

Report shared symbols and single-paper component lines alongside each paper's current size.
Static reachability gives reviewers a way to inspect an extraction. Dynamic calls and unused
definitions in shared modules limit precise attribution, so the effective total is informational.
A second hard threshold would turn this approximation into a pass/fail rule.
