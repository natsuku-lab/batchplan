# Preparing the robot's MJCF

Read this before describing a robot whose file you did not write for the oracle: one from a model collection, an arm and a gripper in separate files, a gripper driven through a tendon. Every section came from an oracle that needed it.

## It must load in MuJoCo, not only in batchplan

`mujoco.MjModel.from_xml_path` needs every mesh the file names, visual ones included; batchplan's loader reads only what collides, so a file can load in batchplan and fail in MuJoCo. Where meshes are missing, drop the visual geoms, and replace a collision mesh with primitives sized from the joints and the bodies they span. Then:

- **Primitives inside a linkage overlap,** and MuJoCo pushes the links apart: exclude those pairs (`<contact><exclude>`), and check that the fingers reach their open and closed widths in MuJoCo with gravity off (`model.opt.gravity[:] = 0`), measured between the pads.
- Say in the report that the fingers' shapes are an approximation: what the oracle measures at the fingertips is of that shape.

## An arm and a gripper in two files

They are one robot to both MuJoCo and batchplan: mount the gripper's root body on the arm's flange (MuJoCo's `<attach>`, or one file written from both), with the mount's offset, and rename what clashes (bodies, materials, default classes). Load the result in both before going on.

## Gains, gravity and damping (step 4's tracking error)

An arm as a model collection writes it often tracks at tens or hundreds of mrad and sags under its own weight:

- **Gravity:** `gravcomp="1"` on every moving body, as a robot's controller compensates gravity.
- **Damping inside a position servo** (`<position kv=...>`, or a `<general>` whose bias has a velocity term) pulls against the commanded velocity, so the arm lags at speed. Move it into a `<velocity>` actuator on the same joint with the same gain: the oracle feeds those the trajectory's velocity (`Actuators.of` tells the two apart by their bias), the same force at rest and none against the motion.
- **One default class holds one actuator default:** a `<position>` and a `<velocity>` in the same class overwrite each other. Give the velocity actuators their gains inline or a class of their own, and check the compiled gains (`model.actuator_gainprm`, `model.actuator_biasprm`).

Done when the reach of step 5 tracks at a few mrad.

## The gripper's numbers

- `Hand.open` and `Hand.closed` are **actuator commands**, in the actuator's units (a tendon-driven gripper's may run 0 to 255); `Hand.joints` are the **joint values** the robot plans with, locked open (name the leader of a mimic or a closed linkage; batchplan derives the rest).
- `Hand.gap` is the pads' distance apart at those joint values: measure it in MuJoCo, between the pads' inner faces, rather than reading it off a datasheet.
- A site that already has z along the fingers and y along their travel still takes a `Frame` in the description: one at the identity pose (`Frame(name, site, Pose.IDENTITY)`).
- `robot.hand_links` and `robot.finger_links` may name frames the loader made where a joint sits off its body's origin, which are no MuJoCo body: map them to bodies before comparing them with MuJoCo's contacts.

## A home configuration

A model collection's keyframe often points the hand elsewhere than the tasks want. Choose the home with `solve_ik` for the hand pose the tasks start from (pointing down over the table's near half, say), seeded from the keyframe, and take the solution nearest it (`IkResult.nearest`). Joints whose range spans more than a turn have solutions a turn apart: wrap them into the range the keyframe uses.
