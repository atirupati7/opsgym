# Releasing opsgym

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds the sdist and
wheel, runs `twine check --strict`, installs the wheel into a clean venv and
creates a Gymnasium environment from it, then creates the GitHub Release. A tag
push does not publish to PyPI.

Publishing to PyPI is a manual step: run the Release workflow by hand
(**Actions → Release → Run workflow**, with the release tag selected as the ref)
once the owner approves. That run repeats the build and checks, then uploads
through [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC).
No PyPI API token is stored in GitHub.

## One-time setup (before the first release)

This happens once, in the PyPI and GitHub web UIs.

1. **PyPI pending publisher.** The `opsgym` project does not exist on PyPI yet,
   so register a *pending* trusted publisher. It turns into a normal one the
   first time it publishes.
   - Sign in at <https://pypi.org> with the account that should own the project
     (2FA must be enabled).
   - Go to **Your account → Publishing → Add a new pending publisher → GitHub**.
   - Fill in exactly:

     | Field | Value |
     |---|---|
     | PyPI Project Name | `opsgym` |
     | Owner | `skelf-labs` |
     | Repository name | `opsgym` |
     | Workflow name | `release.yml` |
     | Environment name | `pypi` |

   - A pending publisher does not reserve the name. If someone else registers
     `opsgym` first, the pending publisher stops working.
2. **GitHub environment.** In <https://github.com/skelf-labs/opsgym/settings/environments>
   create an environment named `pypi`. Recommended: add yourself as a
   *required reviewer*, so the publish job waits for a click after the build and
   checks pass. Optionally restrict its deployment refs to tags matching `v*`.

Optional: do a trial run on TestPyPI first by adding a second pending publisher
on <https://test.pypi.org> and temporarily setting
`repository-url: https://test.pypi.org/legacy/` on the publish step.

## Each release

1. Make sure `main` is green in CI.
2. Set the version in **all three** places. The release workflow refuses to
   publish if they disagree with each other or with the tag:
   - `pyproject.toml` → `[project] version`
   - `src/opsgym/__init__.py` → `__version__`
   - `CITATION.cff` → `version` (not checked by the workflow; keep it in step)
3. Rename the `## [Unreleased]` section of `CHANGELOG.md` to
   `## [X.Y.Z] - YYYY-MM-DD` (and start a new empty `## [Unreleased]` above it).
   On the tag push, the workflow creates the GitHub Release with that section as
   its notes. If the section is missing, the release job fails.
4. Optional dry run: **Actions → Release → Run workflow** on `main`. It runs the
   build and every check, and skips the publish job.
   Or locally:

   ```bash
   python -m pip install --upgrade build twine
   rm -rf dist && python -m build && python -m twine check --strict dist/*
   ```

5. Tag and push (this creates the GitHub Release, not a PyPI upload):

   ```bash
   git switch main && git pull --ff-only
   git tag -a v0.1.0 -m "opsgym 0.1.0"
   git push origin v0.1.0
   ```

6. Once the owner approves a PyPI upload, run **Actions → Release → Run
   workflow** with the tag (e.g. `v0.1.0`) selected as the ref. If you added a
   required reviewer, approve the `pypi` deployment in that run. Then check <https://pypi.org/project/opsgym/> and, from a
   clean venv:

   ```bash
   pip install opsgym==0.1.0
   python -c "import gymnasium, opsgym; gymnasium.make('OpsGym/Knapsack-Easy-v0')"
   ```

7. After the first release, update the README line that says the release is not
   on PyPI, and the install instructions, to `pip install opsgym`.

A version can be uploaded to PyPI only once. If a release is broken, fix it,
bump the version and tag again; do not try to re-push the same tag.
