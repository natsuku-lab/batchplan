//! Nominal stations and collision stock from the Benchmaxx workcells. A fixture's stops,
//! its support surface and the parts already there all remain in the next part's world.

use std::f32::consts::FRAC_PI_2;

use anyhow::{Result, ensure};
use batchplan::glam::Quat;
use batchplan::{ObstacleId, Pose, World};

use super::arm::{self, Stock};

pub enum Layout {
    Chassis {
        feed_mm: u8,
        divider_mm: u8,
    },
    Connectors {
        feed_mm: u8,
        finger_mm: u8,
        guide_mm: u8,
    },
}

pub(super) struct Transfer {
    pub part: usize,
    pub from: Vec<ObstacleId>,
    pub onto: ObstacleId,
    /// Desired pose of the primary shape's center.
    pub seat: Pose,
}

pub(super) struct Cell {
    pub label: String,
    pub fixed: World,
    pub parts: Vec<Stock>,
    pub starts: Vec<Pose>,
    pub grasps: Vec<Pose>,
    pub transfers: Vec<Transfer>,
}

fn station(x: f32, y: f32, z: f32, angle: f32) -> Pose {
    Pose::new(arm::mm([x, y, z]), Quat::from_rotation_z(angle))
}

fn grip(y: f32, z: f32) -> Pose {
    Pose::new(arm::mm([0.0, y, z]), arm::DOWN)
}

impl Layout {
    pub(super) fn fingers(&self) -> Result<u8> {
        match *self {
            Self::Chassis { .. } => Ok(0),
            Self::Connectors { finger_mm, .. } => {
                // The shank is 1.4 mm thinner than the tip. Zero selects the vacuum tool.
                ensure!(
                    finger_mm >= 2,
                    "connector fingers must be at least 2 mm thick, got {finger_mm} mm"
                );
                Ok(finger_mm)
            }
        }
    }

    pub(super) fn build(&self) -> Cell {
        let mut c = Cell {
            label: String::new(),
            fixed: World::default(),
            parts: vec![],
            starts: vec![],
            grasps: vec![],
            transfers: vec![],
        };
        c.add("plate", [0.0, -175.0, -21.5], [870.0, 660.0, 43.0]);
        // Conservative boxes around the two extrusion rails underneath the mounting shoe.
        for x in [-68.0, 68.0] {
            c.add("rail", [x, -252.0, 9.0], [34.0, 256.0, 18.0]);
        }
        c.add("shoe", [0.0, -252.0, 24.0], [210.0, 126.0, 10.0]);
        match *self {
            Self::Chassis {
                feed_mm,
                divider_mm,
            } => {
                c.label = format!("Feed +{feed_mm} mm / divider {divider_mm} mm");
                c.chassis(f32::from(feed_mm), f32::from(divider_mm));
            }
            Self::Connectors {
                feed_mm,
                finger_mm,
                guide_mm,
            } => {
                c.label =
                    format!("Feed +{feed_mm} mm / fingers {finger_mm} mm / guide {guide_mm} mm");
                c.connectors(f32::from(feed_mm), f32::from(guide_mm));
            }
        }
        c
    }
}

impl Cell {
    fn add(&mut self, name: &str, center: [f32; 3], size: [f32; 3]) -> ObstacleId {
        self.fixed.add(arm::block(center, size).named(name))
    }

    fn chassis(&mut self, offset: f32, height: f32) {
        let seat = self.add("chassis", [0.0, -252.0, 34.0], [196.0, 116.0, 10.0]);
        for sign in [-1.0, 1.0] {
            self.add("rim", [sign * 84.5, -252.0, 43.5], [3.0, 84.0, 9.0]);
            self.add("rim", [0.0, -252.0 + sign * 40.5, 43.5], [166.0, 3.0, 9.0]);
            for x in [-65.0, 65.0] {
                self.add(
                    "locator",
                    [x, -252.0 + sign * 49.0, 41.0],
                    [24.0, 13.0, 8.0],
                );
            }
        }
        if height > 0.0 {
            self.add(
                "divider",
                [-120.0, -250.0, height / 2.0],
                [20.0, 76.0, height],
            );
        }
        let left = self.add(
            "input",
            [-195.0 - offset, -257.0, 10.0],
            [112.0, 166.0, 20.0],
        );
        let right = self.add("tray", [195.0, -257.0, 10.0], [100.0, 166.0, 20.0]);
        let slots = [
            (
                "board",
                [108.0, 22.0, 5.0],
                -220.0 - offset,
                -257.0,
                20.0,
                -231.0,
            ),
            (
                "battery",
                [84.0, 36.0, 6.0],
                -175.0 - offset,
                -257.0,
                4.0,
                -266.0,
            ),
            ("camera", [60.0, 30.0, 9.0], 195.0, -229.0, -62.0, -252.0),
            ("speaker", [36.0, 22.0, 6.0], 195.0, -285.0, 64.0, -266.0),
        ];
        for (name, size, x, y, end_x, end_y) in slots {
            let [a, b, h] = size;
            let (support, width, length, yaw) = if x < 0.0 {
                (left, b, a, -FRAC_PI_2)
            } else {
                (right, a, b, 0.0)
            };
            for sign in [-1.0, 1.0] {
                self.add(
                    "stop",
                    [x + sign * (width / 2.0 + 8.0), y, 21.5],
                    [4.0, length + 8.0, 3.0],
                );
            }
            self.transfers.push(Transfer {
                part: self.parts.len(),
                from: vec![support],
                onto: seat,
                seat: station(end_x, end_y, 39.0 + h / 2.0, yaw + FRAC_PI_2),
            });
            self.starts.push(station(x, y, 20.0 + h / 2.0, yaw));
            self.grasps
                .push(grip(if name == "camera" { -8.0 } else { 0.0 }, h / 2.0));
            self.parts.push(Stock {
                name: name.into(),
                shapes: vec![arm::block([0.0; 3], size)],
            });
        }
    }

    fn connectors(&mut self, offset: f32, gap: f32) {
        self.add("nest", [0.0, -252.0, 34.0], [196.0, 92.0, 10.0]);
        let seat = self.add("nest", [0.0, -252.0, 47.0], [192.0, 56.0, 16.0]);
        for side in [-1.0, 1.0] {
            self.add(
                "guide",
                [0.0, -252.0 + side * (gap / 2.0 + 5.0), 60.0],
                [192.0, 10.0, 10.0],
            );
        }
        let feed = -182.0 - offset;
        let input = self.add("input", [feed, -220.0, 10.0], [98.0, 232.0, 20.0]);
        let output = self.add("tray", [182.0, -220.0, 10.0], [98.0, 232.0, 20.0]);
        let mut unload = vec![];
        for (i, slot) in (-2_i16..=2).enumerate() {
            let x = 38.0 * f32::from(slot);
            let y = -220.0 - 43.0 * f32::from(slot);
            let mut supports = vec![seat];
            for side in [-1.0, 1.0] {
                for center in [feed, 182.0] {
                    self.add("stop", [center + side * 21.0, y, 22.0], [4.0, 24.0, 4.0]);
                }
                supports.push(self.add("stop", [x + side * 15.5, -252.0, 56.0], [2.0, 20.0, 2.0]));
                for end in [-1.0, 1.0] {
                    supports.push(self.add(
                        "toe",
                        [x + end * 10.0, -252.0 + side * 10.5, 55.85],
                        [5.0, 2.0, 1.7],
                    ));
                }
            }
            self.starts.push(station(feed, y, 25.0, 0.0));
            self.grasps.push(grip(0.0, 2.0));
            self.parts.push(header(i + 1));
            self.transfers.push(Transfer {
                part: i,
                from: vec![input],
                onto: seat,
                seat: station(x, -252.0, 60.0, 0.0),
            });
            unload.push(Transfer {
                part: i,
                from: supports,
                onto: output,
                seat: station(182.0, y, 25.0, 0.0),
            });
        }
        self.transfers.extend(unload.into_iter().rev());
    }

    /// All shapes of a connector travel together. Rebuild in a stable order at each stop.
    pub fn world(&self, poses: &[Pose]) -> World {
        let mut world = self.fixed.clone();
        let stock = self.parts.iter().zip(poses);
        for (part, &pose) in stock {
            for shape in &part.shapes {
                world.add(shape.transformed(pose).named(&part.name));
            }
        }
        world
    }
}

fn header(number: usize) -> Stock {
    let mut shapes = vec![arm::block([0.0; 3], [26.0, 16.0, 10.0])];
    for side in [-1.0, 1.0] {
        shapes.push(arm::block([side * 11.9, 0.0, 6.5], [2.2, 16.0, 3.0]));
        shapes.push(arm::block([0.0, side * 6.9, 6.5], [21.6, 2.2, 3.0]));
    }
    shapes.push(arm::block([0.0, 5.5, 11.0], [18.0, 4.0, 12.0]));
    Stock {
        name: format!("J{number}"),
        shapes,
    }
}
