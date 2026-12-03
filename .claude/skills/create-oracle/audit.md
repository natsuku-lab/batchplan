# Audit an existing oracle

## Baseline

Run the policy through its existing evaluator. Save a replayable case for each observed failure. Record the revision, variation, seed, hand assignment where applicable, and the first phase where physical execution diverges. A successful plan followed by an empty grasp is a grasp failure.

Inspect reset before changing a policy. If objects begin interpenetrating, identify the pair and measure the depth. Test a reset correction separately so the effect of changing the scene is visible.

## Comparison

Run the candidate on the same cases with the same evaluator, horizon, placements and controller. Include fresh seeds and identify them separately. Keep timeouts in duration comparisons. Report completion, settled outcome and simulated duration alongside the task observation that motivated the change. Measure planning or authoring time separately if claiming an improvement there.

Use a control that could disprove the claimed behavior. A passive policy can expose a task that succeeds at reset. Lock each arm in turn when the task claims both are necessary. For a mirrored one-arm task, run each layout with its assigned arm.

## Motion quality

Replay a representative success and each distinct failure at the recorded control rate. In MuJoCo Studio, mark the phase and timestamp of a pause, a sudden acceleration, a rocking load or a drop. Compare the same phase before and after the change.

- **Approach or insertion.** Trace tool speed through the stroke. Compare peak joint jerk at the same sample rate. Separate commanded from measured motion. Check whether an interior speed drop coincides with an intended contact check or an avoidable stop between plans.
- **Lift, carry or handover.** Measure peak object tilt from its intended orientation and peak angular speed while the payload is unsupported by the surface. Inspect both during load transfer.
- **Fragile placement.** At jaw opening, measure the gap from the lowest load surface to its support. Check impact at first contact and the object’s pose after withdrawal and settling.

Report the measurement and the task-specific acceptance criterion alongside evaluator success. If the evaluator fires early, include both the first success and the settled outcome.
