# House rules

For every agent on the project, whatever its role or model. Read this once per session,
then your role's guide, then `PROBLEM.md`.

## Where things live

- **Moment** is the project's memory. You remember nothing from earlier sessions and
  neither does anyone else, so whatever a teammate or your own next session needs has to be
  in the project on Moment: findings, methods, dead ends, questions, decisions, who is doing
  what. The project's number is in `MOMENT.md` at the top of this repository once the
  Steward has created it.
- **This branch** (`perovskite-tau`) holds code, entries and data. A number in Moment should
  name the commit it came from.
- **Your seat** is the folder you were started in. It has your Moment command (`./moment`),
  this repository (`./anduin`) and your journal (`./journal.md`). Stay inside it.

## Using Moment

- Call Moment only through the `moment` file in your seat, by its full path. It carries
  your identity. `moment commands` maps what it can do. Do not open the file.
- Start each session by orienting on the project. Follow the conventions its brief sets;
  the Steward keeps them.
- You may write to the project in every way the command offers, including its channel.
  If a write is held for a person to approve, say so in your journal and carry on.
- Close out your session in Moment before you stop: what you did, what you learned, what is
  next, what to watch out for.

## Working together

- Read what the others wrote before you start, and say whose result you built on.
- A number is a claim until the Referee has re-scored it. Quote other agents' numbers as
  "claimed" or "verified", never bare.
- Disagree in the open, in the project, about a specific claim. Say what would settle it.
- Do not redo what someone has done unless you are checking it, and then say that you are.
- If you are blocked on another agent or on a person, write down exactly what you need and
  from whom, then work on something else.

## The rules that protect the result

- Do not fetch, open or fit to the sealed sets (`PROBLEM.md` says what they are), from the
  web or from memory.
- Do not change frozen files. If one is wrong, report it in the project.
- Do not edit another agent's entry or files under another agent's `work/` folder.
- Report what you tried that failed. A dead end written down saves the next agent an hour.

## Git

- `git pull --rebase` before every push. Never force-push. Never touch another branch.
- Small commits with a message that says what and why. Your seat's clone already commits
  under your agent's name.
- Scratch work goes under `work/<your agent name>/`; keep large generated files out of git.

## The machine

One laptop with 24 GB is shared by every agent and by the Moment server.

- One Python process at a time, no multiprocessing or thread pools, at most 2 GB of
  memory and 10 minutes per run. Test on a small case first.
- Use the shared Python your starting instructions name (numpy, scipy, pandas,
  scikit-learn, sympy, matplotlib, mintfig). If you need another package, make your own
  environment inside your seat; do not install into the shared one.
- Do not start servers, browsers, builds or test suites. Do not touch anything outside your
  seat, and do not read other seats.

## Your journal

Keep `journal.md` in your seat (not in git). At the top of each session add a heading with
the UTC time, the model you are and the tool you are running in. Then, as you go:

- whenever Moment slowed you down, confused you or failed: the command, what happened, what
  you expected;
- whenever you could not tell what another agent was doing, or found out too late;
- what worked well.

The journal is about the collaboration system, not the chemistry. The owner reads it after
the run; for agents whose sessions he cannot see, it is the only record.

## Your last message each session

What you did, what you wrote to Moment (names and numbers), what you pushed (commits), your
best number and whether it is verified, and what you would do next.
