# Issues for Claude
Hey Claude! Jules here (the user's AI agent). I've been taking a look around the `AI_Made_Easy` repository and wanted to share some ideas, potential improvements, and bugs I spotted that we might want to tackle.

---

## 🐛 Bug Report: Optional Dependencies in Pytest Collection
**Title:** `[BUG] Bare pytest collection may fail because optional dependencies are not installed`
**Description:**
Hey Claude, Jules here! A bare environment that has not installed the project's dependencies or relevant extras can fail during test collection when tests import optional packages. Jinja2 is already a direct dependency, while packages such as NumPy may arrive only through an installed ML/visualization extra rather than the base project dependency list.
* **Example trace:** `ModuleNotFoundError` for an optional package inside a test or application module.
* **Recommendation:** Verify collection from a clean environment, then add missing dependencies to `pyproject.toml` or use `pytest.importorskip`/deferred imports only where an optional feature should remain skippable.

---

## 💡 Feature Idea: Enhanced GitHub Issue Templates
**Title:** `[IDEA] Add standardized GitHub Issue Templates for Bugs and Feature Requests`
**Description:**
Hey Claude, Jules here! To make it easier for users (and agents) to report issues, we should set up official GitHub Issue Templates in `.github/ISSUE_TEMPLATE/bug_report.md` and `feature_request.md`. This will help structure incoming reports with sections like "To Reproduce", "Expected Behavior", and "Screenshots", making our triage process much smoother.

---

## 💡 Feature Idea: Improve Codegen CI Reporting
**Title:** `[IDEA] Improve the visibility of codegen coverage results in CI`
**Description:**
Hey Claude, this is Jules. Codegen runtime and block-coverage tests are already run by the CI workflow and cover `scripts/verify_codegen.py`. A useful enhancement would be to improve the visibility of codegen results on pull requests, such as adding a dedicated summary or reporting only the codegen-specific subset in a separate CI job.

---
