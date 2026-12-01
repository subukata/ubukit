# Agent instructions

Before changing anything, read `DESIGN.md` (what UbuKit is and why) and
`CONTRIBUTING.md` (how to change it, the checks, and when a change is done).
This file adds only what is specific to agents.

## Boundaries

Unless the maintainer asks for it:

- do not push tags, publish packages, merge pull requests, or change
  repository settings, environments or secrets;
- do not add dependencies or CI actions;
- do not start a GitHub Actions workflow (dispatching or re-running one, or
  anything else that triggers one), except CI on a pull request, which a
  push to it starts on Ubuntu at no cost while the repository is public. Say
  which workflow, how many jobs and on which systems before asking: Actions
  minutes are the maintainer's, and paid while the repository is private.

One standing exception: merge a light pull request (`CONTRIBUTING.md`,
"Weight of a change") once CI passes, as a merge commit, and delete its
branch.

Never:

- relax a test, a tolerance or the fixtures to make a change pass;
- add network, file or process access to the library;
- work around a principle in `DESIGN.md` instead of proposing to change it;
- put an unpublished method, or anything that reveals one, in this public
  repository (`DESIGN.md`, "Scope").

## Working

- Match the effort to the weight of the change (`CONTRIBUTING.md`): a
  light change needs the checks and CI only, without benchmarks, outside
  reviews or long descriptions.
- Reviews cover every file in scope, or a scope agreed first, and say what
  was read. Confirm a suspicion by running code before reporting it.
- Choose a design by how the library should look in the long run
  (`DESIGN.md`, principle 9), not by the size of the change or what is
  easiest to build on today; a smaller diff is a reason only between designs
  that are equally sound.
- The rules serve the library. When one stands in the way of a better
  design, or no longer fits how UbuKit is developed, propose changing it,
  with the reason, rather than keeping to it out of habit.
- The work may go on from another machine, with another agent or in
  another session. Leave what the next one needs where `CONTRIBUTING.md`
  ("Working from any machine") says, not in your own memory or local files,
  and start by reading the open tracking issue.
- Keep the repository in English: code, comments, documents and commit
  messages.
