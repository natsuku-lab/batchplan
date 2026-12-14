//! A pick and a place per transfer. Batch the layouts sharing a tool. The next transfer uses
//! the previous one's actual release pose. Rejected layouts leave the batch at that step.

use anyhow::{Context, Result, ensure};
use batchplan::glam::Vec3;
use batchplan::{Hand, IkOptions, Pick, Place, Pose, TaskOptions, World, WorldId};

use super::arm::{self, Arm, CLOSED, OPEN};
use super::motion::Cycle;

const STANDOFF: f32 = 0.05;

fn check_pose(actual: Pose, target: Pose, part: &str) -> Result<()> {
    let error = actual.inverse().mul_pose(target);
    let angle = 2.0 * error.rotation.xyz().length().atan2(error.rotation.w.abs());
    ensure!(
        error.position.length() < 0.0001 && angle < 0.001,
        "{part} misses its fixture by {:?} m and {angle} rad",
        error.position
    );
    Ok(())
}

fn transfer(arm: &Arm, cycles: &mut [Cycle], step: usize, options: &TaskOptions) -> Result<()> {
    let dev = &arm.device;
    let robot = dev.robot();
    let mut scenes: Vec<World> = cycles.iter().map(Cycle::world).collect();
    let mut picks = vec![];
    for (i, c) in cycles.iter_mut().enumerate() {
        if c.stop.is_some() {
            continue;
        }
        let transfer = &c.cell.transfers[step];
        let j = transfer.part;
        c.part = j;
        let ids = scenes[i].named(&c.cell.parts[j].name);
        let mut pick = Pick::new(c.joints(), ids[0], [c.cell.grasps[j]]);
        pick.world = WorldId(i);
        pick.parts = ids[1..].to_vec();
        pick.support.clone_from(&transfer.from);
        pick.approach = STANDOFF;
        pick.lift = Vec3::Z * STANDOFF;
        picks.push(pick);
    }
    if picks.is_empty() {
        return Ok(());
    }

    let picked = batchplan::pick(dev, &dev.upload(&scenes)?, &picks, options)?;
    let mut places = vec![];
    let answers = picks.into_iter().zip(picked);
    for (pick, result) in answers {
        let i = pick.world.0;
        let c = &mut cycles[i];
        let j = c.part;
        let object = scenes[i][pick.object].pose;
        let target = object.mul_pose(c.cell.grasps[j]);
        let mut candidates = match result {
            Ok(plans) => plans,
            Err(stop) => {
                c.reject(arm, stop, target, &options.ik)?;
                continue;
            }
        };
        let take = candidates.pop().context("pick returned no plan")?;
        c.append(
            robot,
            take.transit.as_ref().context("missing pick transit")?,
        )?;
        c.append(robot, &take.approach)?;
        let tcp = robot.ee_pose(c.joints(), Hand(0));
        check_pose(tcp, target, &c.cell.parts[j].name)?;
        c.grip(arm, scenes[i].clone(), pick.object, CLOSED)?;
        // Carry the measured grasp through the lift and the transit. No pose snap at handoff.
        c.load = Some(tcp.inverse().mul_pose(object));
        let mut held = take.effect;
        held.grasp = object.inverse().mul_pose(tcp);
        let jaw = arm.full.robot().dof() > 4;
        if jaw {
            held.locked = arm::fingers(CLOSED);
        }
        held.spheres.tolerance = if jaw { 0.0007 } else { 0.002 };
        scenes[i].remove(pick.object)?;
        for id in pick.parts {
            scenes[i].remove(id)?;
        }
        c.append(robot, &take.depart)?;
        let transfer = &c.cell.transfers[step];
        let mut place = Place::new(c.joints(), held, [transfer.seat]);
        place.world = pick.world;
        place.lower = -Vec3::Z * STANDOFF;
        place.retreat = STANDOFF;
        place.support = vec![transfer.onto];
        if jaw {
            place.open.push(Default::default());
        }
        places.push(place);
    }
    if places.is_empty() {
        return Ok(());
    }

    let placed = batchplan::place(dev, &dev.upload(&scenes)?, &places, options)?;
    let answers = places.into_iter().zip(placed);
    for (place, result) in answers {
        let c = &mut cycles[place.world.0];
        let j = c.part;
        let seat = c.cell.transfers[step].seat;
        let mut candidates = match result {
            Ok(plans) => plans,
            Err(stop) => {
                c.reject(arm, stop, seat.mul_pose(place.held.grasp), &options.ik)?;
                continue;
            }
        };
        let put = candidates.pop().context("place returned no plan")?;
        c.append(
            robot,
            put.transit.as_ref().context("missing place transit")?,
        )?;
        c.append(robot, &put.approach)?;
        c.load = None;
        let name = &c.cell.parts[j].name;
        check_pose(c.current().poses[j], seat, name)?;
        let world = c.world();
        let id = world.named(name)[0];
        c.grip(arm, world, id, OPEN)?;
        c.append(robot, &put.depart)?;
    }
    Ok(())
}

pub(super) fn plan(arm: &Arm, cycles: &mut [Cycle]) -> Result<()> {
    let options = TaskOptions {
        ik: IkOptions {
            position_tolerance: 0.00005,
            rotation_tolerance: 0.0005,
            ..Default::default()
        },
        tool_speed: Some(0.24),
        ..Default::default()
    };
    for step in 0..cycles[0].cell.transfers.len() {
        if step == cycles[0].cell.parts.len() {
            for cycle in &mut *cycles {
                if cycle.stop.is_none() {
                    cycle.dispense(arm, &options.ik)?;
                }
            }
        }
        transfer(arm, cycles, step, &options)?;
    }
    for cycle in cycles {
        if cycle.stop.is_none() {
            cycle.home(arm)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use batchplan::TaskStep;

    use super::super::arm::Arm;
    use super::super::cell::Layout;
    use super::super::motion::Cycle;
    use crate::Args;

    fn arm(finger_mm: u8) -> Result<Arm> {
        let args = Args {
            count: None,
            gpu: false,
            cpu: true,
            save: None,
        };
        Arm::try_new(&args, finger_mm)
    }

    #[test]
    fn raising_the_divider_first_diverts_the_board_then_blocks_the_shoulder() -> Result<()> {
        let arm = arm(0)?;
        let mut cycles = [100, 175, 220].map(|divider_mm| {
            let layout = Layout::Chassis {
                feed_mm: 0,
                divider_mm,
            };
            Cycle::new(&arm, layout.build())
        });
        super::plan(&arm, &mut cycles)?;
        let [low, medium, tall] = &cycles;
        let crossing = |cycle: &Cycle| {
            let mut centers = cycle.frames.iter().map(|s| s.poses[0].position);
            centers
                .find(|p| p.x >= -0.120)
                .context("board never crossed the divider")
        };
        let over = crossing(low)?;
        let around = crossing(medium)?;
        assert!(
            low.stop.is_none() && medium.stop.is_none(),
            "both lower dividers admit complete cycles"
        );
        assert!(
            over.z > 0.100 && (over.y + 0.250).abs() < 0.038,
            "the board goes over the low panel"
        );
        assert!(
            around.z < 0.175 && (around.y + 0.250).abs() > 0.038,
            "the board passes the end of the higher panel"
        );

        let stop = tall
            .stop
            .as_ref()
            .context("the tall panel blocks the shoulder")?;
        assert_eq!(
            stop.step(),
            TaskStep::Transit,
            "both endpoint poses are reachable"
        );
        assert_eq!(
            tall.cell.parts[tall.part].name, "camera",
            "the first two transfers fit"
        );
        let (link, id) = tall.interference().context("missing shoulder contact")?;
        assert_eq!(link, "upper", "raising the tool cannot lift this casting");
        assert_eq!(
            tall.cell.fixed[id].name.as_deref(),
            Some("divider"),
            "the panel reaches the casting"
        );
        Ok(())
    }

    #[test]
    fn a_blocked_withdrawal_does_not_stop_the_other_nests() -> Result<()> {
        let arm = arm(7)?;
        let mut cycles = [(32, 0), (40, 89), (40, 90)].map(|(guide_mm, feed_mm)| {
            let layout = Layout::Connectors {
                finger_mm: 7,
                guide_mm,
                feed_mm,
            };
            Cycle::new(&arm, layout.build())
        });
        super::plan(&arm, &mut cycles)?;

        let [tight, fits, far] = &cycles;
        let release = tight
            .stop
            .as_ref()
            .context("36 mm open fingers in a 32 mm guide")?;
        assert_eq!(
            release.step(),
            TaskStep::Depart,
            "the closed gripper can seat J1"
        );
        let (link, id) = tight.interference().context("missing jaw contact")?;
        assert!(link.ends_with("_jaw"), "the opened finger hits the fixture");
        assert_eq!(
            tight.cell.fixed[id].name.as_deref(),
            Some("guide"),
            "the guide blocks it"
        );
        assert_eq!(tight.frames.len(), 1, "don't animate a rejected trajectory");

        let reach = far.stop.as_ref().context("J5 is beyond full extension")?;
        assert_eq!(
            reach.step(),
            TaskStep::Reach,
            "the 40 mm guide clears the jaws"
        );
        assert_eq!(
            far.cell.parts[far.part].name, "J5",
            "the first four pickups fit"
        );

        assert!(
            fits.stop.is_none(),
            "one millimeter closer completes the cycle"
        );
        let end = fits.current();
        let unloads = fits.cell.transfers.iter().skip(5);
        for task in unloads {
            let j = task.part;
            assert!(
                end.marks[j] > 0.999,
                "the nozzle crossed the entire well of J{}",
                j + 1
            );
            super::check_pose(end.poses[j], task.seat, &fits.cell.parts[j].name)?;
        }
        assert_eq!(
            fits.joints(),
            arm.device.robot().default_q(),
            "the arm returned home"
        );
        Ok(())
    }
}
