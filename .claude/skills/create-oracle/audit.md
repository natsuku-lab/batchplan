# Audit an existing oracle

## Baseline

Run the policy through its existing evaluator. Save a replayable case for each observed failure. Record the revision, variation, seed, hand assignment where applicable, and the phase of its [first divergence](#first-divergence). A successful plan followed by an empty grasp is a grasp failure.

Inspect reset before changing a policy. If objects begin interpenetrating, identify the pair and measure the depth. Test a reset correction separately so the effect of changing the scene is visible.

## First divergence

Record three things on the simulation clock and read them in this order, at the earliest moment the rollout leaves its plan:

- **What the planner said.** Each command’s result: where a path stopped, each hand’s errors, the contacts named, whether a recovery ran. [Failed requests](../../../AGENTS.md#diagnose-a-failed-request-in-order)
- **What the physics did.** Commanded against measured joints and jaw opening, a stationary arm’s included; the hand’s speed entering contact; the contacts the phase allowed against those it did not; the object’s [drift in the hand](../../../docs/python.md#measuring-a-grasp-in-mujoco).
- **What came of it.** When each evaluator stage first changed, the margin of each left unmet, and whether success still holds a fraction of a second after it was first reported.

Fix the physical cause the earliest of them shows (the bite’s height, the held part’s spheres, the stroke’s line, one contact rule, a staging pose) before widening a tolerance.

## Comparison

Run the candidate on the same cases with the same evaluator, horizon, placements and controller. Include fresh seeds and identify them separately. Keep timeouts in duration comparisons. Report completion, settled outcome and simulated duration alongside the task observation that motivated the change. Measure planning or authoring time separately if claiming an improvement there.

Use a control that could disprove the claimed behavior. A passive policy can expose a task that succeeds at reset. Lock each arm in turn when the task claims both are necessary: it fails both ways. For a mirrored one-arm task, run each layout with its assigned arm. Run one seed twice: the commanded trajectories match where no call takes a `time_budget` and no `Follower` replans, which plans under one. [Determinism](../../../docs/planning.md#time-budgets-and-determinism)

## Motion quality

Replay a representative success and each distinct failure at the recorded control rate. In MuJoCo Studio, mark the phase and timestamp of a pause, a sudden acceleration, a rocking load or a drop. Compare the same phase before and after the change.

- **Approach or insertion.** Trace tool speed through the stroke. Compare peak joint jerk at the same sample rate. Separate commanded from measured motion. Check whether an interior speed drop coincides with an intended contact check or an avoidable stop between plans.
- **Lift, carry or handover.** Measure peak object tilt from its intended orientation and peak angular speed while the payload is unsupported by the surface. Inspect both during load transfer.
- **Fragile placement.** At jaw opening, measure the gap from the lowest load surface to its support. Check impact at first contact and the object’s pose after withdrawal and settling.

Report the measurement and the task-specific acceptance criterion alongside evaluator success, both as first reported and as settled.
