---
name: changelog
description: Update CHANGELOG.md for llmleaf before a git commit. Use before every commit in this repository that changes behavior, configuration, APIs, the pricing dataset, clients or anything else a user or operator could notice, and whenever the user asks to update the changelog or bump the version.
---

# Changelog before commit

Run this before `git commit` in llmleaf. The changelog entry goes into the same commit as the change it describes.

## Where the version lives

The release version exists only in `CHANGELOG.md` and in git tags (`vX.Y.Z`). The crate versions in `Cargo.toml` stay at `0.1.0`. The release workflow (`.github/workflows/release.yml`) stamps the client packages from the tag name. Do not edit any Cargo.toml, package.json or build file to bump a version.

## Steps

1. Collect what changed.
   - Staged and unstaged work: `git diff HEAD --stat`, then read the diff.
   - Commits that are not in the changelog yet: `git log --format='%h %s%n%b' $(git log -1 --format=%H -- CHANGELOG.md)..HEAD`.
2. Decide whether the change needs an entry. Skip the changelog for changes nobody outside the repo can notice: tests only, CI only, internal refactors, comments, agent or skill files. Say in your reply that you skipped it and why.
3. Pick the version section.
   - The top `## [vX.Y.Z] - YYYY-MM-DD` section is the current one.
   - If `git tag -l vX.Y.Z` prints the tag, that version is released. Open a new section above it with the patch number raised by one (v0.6.8 becomes v0.6.9) and today's date.
   - If the tag does not exist, add to the current section and set its date to today.
   - When the user asks for a bump, open the new section even if the current one is untagged. Raise the minor or major number only when the user asks for it.
4. Write the entry in the file's existing structure: a one-line summary under the version heading, `### Highlights`, then topic sections (`### Provider Changes`, `### Security`, `### Pricing dataset`, ...) with `####` subsections where a topic is large.
5. For a new section, add its compare link at the bottom, above the previous one:
   `[v0.6.9]: https://github.com/codefionn/llmleaf/compare/v0.6.8...v0.6.9`
6. Stage `CHANGELOG.md` together with the change and commit both at once.

Do not create or push tags. Releasing is the user's decision.

## How to write entries

- Write for an operator who runs llmleaf. Say what changed and what they will see, not how the code was restructured.
- Name the exact config keys, endpoints, CLI commands, provider kinds and model ids in backticks.
- Give numbers where there are numbers: prices per MTok, limits, defaults, counts.
- Mention breaking or refused-at-startup behavior plainly, since operators need to act on it.
- One idea per bullet. Short sentences, active voice.
- No em dashes. Use a period or a comma instead.
- No filler words such as "comprehensive", "robust", "seamless", "enhanced" or "various".
- Bold labels at the start of a bullet only when a bullet group needs a name (a provider, a feature).
