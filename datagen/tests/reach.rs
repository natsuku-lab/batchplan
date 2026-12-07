//! Reach demonstrations refuse goals and options they cannot make episodes of.

#[path = "../examples/common/mod.rs"]
mod common;

use batchplan::{Device, Error, Hand, IkProblem, World, WorldId};
use batchplan_data::datagen::{self, DemoOptions};

#[test]
fn reach_demonstrations_need_a_first_hand_target() {
    let robot = common::two_pandas().unwrap();
    let cpu = Device::cpu(&robot).unwrap();
    let worlds = cpu.upload(&[World::default()]).unwrap();
    let goals = [IkProblem {
        world: WorldId(0),
        targets: vec![None, Some(robot.ee_pose(robot.default_q(), Hand(1)))],
        seed: None,
        hold: vec![],
        holding: vec![],
        tool_offsets: vec![],
    }];
    let err = datagen::demonstrations(&cpu, &worlds, &goals, &DemoOptions::default()).unwrap_err();
    assert!(
        matches!(err, Error::Input(_)),
        "a goal for the second hand alone is refused, not {err:?}"
    );
}

/// Demonstrations without end, at a speed of nothing or with frames no time apart, are refused
/// on every device.
#[test]
fn reach_demonstrations_need_a_speed_and_a_frame_period() {
    let robot = common::panda().unwrap();
    let goals = [IkProblem::new(robot.ee_pose(robot.default_q(), Hand(0)))];
    for d in common::devices(&robot) {
        let worlds = d.upload(&[World::default()]).unwrap();
        for o in [
            DemoOptions {
                speed_scale: (0.0, 1.0),
                ..DemoOptions::default()
            },
            DemoOptions {
                dt: 0.0,
                ..DemoOptions::default()
            },
        ] {
            let demos = datagen::demonstrations(&d, &worlds, &goals, &o);
            assert!(matches!(demos, Err(Error::Input(_))), "{}: {o:?}", d.name());
        }
    }
}
