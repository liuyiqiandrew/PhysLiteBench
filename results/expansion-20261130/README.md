# PhysLiteBench 100-task release

The roster includes the original 13 tasks and 87 reviewed additions. The 50 tasks from the previous release have matching source hashes. The latest 50 each have links to their public instructions, qualification scores, physics review and controls. [Active roster](../task-roster.json) · [Fifty new tasks](new-tasks.md) · [Previous release](../expansion-20261128/README.md)

## GPT-5.6 Luna High success rates

The paired hint study finished on Dec. 1, 2026 at 10:52 PM EST. It covers all 100 tasks with three fresh attempts per hint condition for each task.

| Condition | Passes / attempts | Pass rate | Scored failures | Agent timeouts | Verifier timeouts | Other execution errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unhinted qualification | 0 / 300 | 0.0% | 300 | 0 | 0 | 0 |
| General hint | 29 / 300 | 9.7% | 217 | 48 | 1 | 5 |
| Physics hint | 70 / 300 | 23.3% | 177 | 47 | 1 | 5 |

The unhinted row reports the trials used to select the tasks, so it measures qualification. The general hint tells the solver to check and test its implementation. The physics hint gives a task-specific physical principle. Each matched pair uses the same task inputs, grader, runtime and time limits. Task and condition order were shuffled before running. [Frozen hint plan with exact prompts](hint-plan.json)

A pass requires a completed native turn, reward 1 and no execution exception. The pass rate includes all started attempts in the matched set, including timeouts. The other execution error column includes 6 network stream disconnections. It also includes 4 API rate-limit errors. [Results JSON](hint-results.json) · [Per-attempt evidence](hint-attempts.json)

## Unhinted qualification and physics audit

All 300 unhinted attempts completed with reward zero and no recorded agent or verifier timeout. Reviewers classified 277 failures as predominantly physical. Of the 100 tasks, 77 had three predominantly physical failures and 23 had two. The other 23 zero scores involved mixed, mathematical, numerical or implementation errors. Qualification required three completed zero scores per task and at least two predominantly physical failures. [Qualification counts](qualification-summary.json) · [Per-task qualification records](../task-roster.json)

For one cubic-aperture trial, the archived verifier cast a complex residual to real. The reviewer recomputed the magnitude error and confirmed the zero score. The other two attempts independently established the required physical failures. [Cubic-aperture review](../cubic-conversion-aperture-records-qualification-review.json)

The new task scores and physics reviews are linked by SHA-256 digests of their native session IDs. The science controls require the oracle to pass and the completed shortcut to fit calibration while failing hidden predictions. The Project Two harness dry run prepared 100 draft cells and 200 review assignments. [Frozen manifest used for evaluation](frozen-task-roster.json) · [Harness compatibility](harness-compatibility.json)
