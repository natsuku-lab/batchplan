---
name: create-oracle
description: Build a scripted reference policy with batchplan, diagnose a failed phase, or audit how a successful rollout moves.
---

# Create an oracle

An oracle uses the scene state to choose robot commands. The simulator tells you whether those commands accomplished the task.

1. **Define success.** Find the task’s reset, action interface and evaluator. Identify the physical observation that proves the requested outcome and which contacts are allowed. For an existing policy, [capture the baseline](audit.md#baseline) before editing it.
2. **Connect the robot.** Reuse the project’s robot model, scene adapter and controller. Check that the tool pose computed from the measured joints agrees with the simulator. An existing rollout can supply this check. For a new robot or a disagreement, follow [robot setup](robot.md). Proceed when a short commanded motion reaches the intended frame in simulation.
3. **Implement the motion.** Start from the measured state. When an object has known grasp sites or tool features, resolve them on its live instance. Choose the [batchplan operation](../../../AGENTS.md#choose-the-call) for the next physical change. Execute through the controller and advance when the expected change is observed. Use the [phase guide](tasks.md) to plan a contact motion or diagnose a stopped path, lost grasp or returning obstacle.
4. **Verify the outcome.** Run through the task’s normal entry point across its supported variations. Check the evaluator and the physical observation from step 1. For a placement, finish withdrawal and check again after settling. Report the cases that passed, the first failed phase in any misses, and how to replay them. For an audit, [compare matched replays](audit.md#motion-quality) for stop-go motion and payload stability, including successful runs.

For a runnable example, see the [MuJoCo oracle](../../../docs/oracle.md#running-it). Its scene and robot description are examples in the source checkout. Projects that already have a runner can use the installed batchplan API directly.
