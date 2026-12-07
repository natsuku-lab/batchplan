# Docs

Start with the [README](../README.md)'s quick start. Then read the page for the job at hand; each page owns its topic, and the others link to it. [`api.md`](api.md) lists every type and function, generated from the rustdoc.

## Using batchplan

| Job | Page |
|---|---|
| Load a robot, make a device | [`robots.md`](robots.md): file formats, joints, several arms and hands, collision spheres and qualifying them, holding objects, meshes, devices and embedding |
| Describe the scene | [`perception.md`](perception.md): obstacles, allowed contacts, scene files; distance grids, depth images, masking the robot, fused maps |
| Solve IK, plan around obstacles or time a path | [Planning](planning.md) |
| Trace tool waypoints or blend consecutive paths | [Tool paths](tool-paths.md) |
| Pick, place or transfer a held object | [Manipulation tasks](tasks.md) |
| Execute a trajectory in a changing scene or servo to a moving target | [Live motion](live.md) |
| Grasp what cameras see | [`grasps.md`](grasps.md): the gripper, finger openings, grasps of measured surfaces |
| Set a thing down | [`placing.md`](placing.md): releases, rests on measured supports, letting go into a container |
| Turn a knob, draw a drawer | [`turning.md`](turning.md) |
| Make training data | [`training-data.md`](training-data.md): the optional crate `batchplan-data` |
| Call it from Python | [`python.md`](python.md) |
| Write a program as a coding agent | [`../AGENTS.md`](../AGENTS.md) |
| Tell objects apart in depth | [`../miru/README.md`](../miru/README.md): the optional crate `batchplan-miru` |
| Check a release in simulation | [`oracle.md`](oracle.md) |
| Look up a number | [`benchmarks.md`](benchmarks.md): every measurement, and the commands that reproduce it |

## Working on batchplan

| | |
|---|---|
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | Building and testing, the style guide, and what a change needs |
| [`../CLAUDE.md`](../CLAUDE.md) | The design rules, invariants and working rules |
| [`architecture.md`](architecture.md) | How the code fits together |
| [`verification.md`](verification.md) | Which tests hold which promise, and running them |
