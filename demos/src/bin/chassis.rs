//! A SCARA seats four modules with twin vacuum cups. Raise the divider and the board goes
//! over it, around it, then the upper arm blocks the transfer to the camera feeder.
//!
//!   cargo run --release --bin chassis
//!   cargo run --release --bin chassis -- 6 --cpu --save chassis.rrd

use anyhow::Result;
use batchplan_demos::Args;
use batchplan_demos::assembly::{self, Layout};

fn main() -> Result<()> {
    let layouts =
        [(0, 0), (0, 100), (0, 175), (0, 220), (98, 0), (99, 0)].map(|(feed_mm, divider_mm)| {
            Layout::Chassis {
                feed_mm,
                divider_mm,
            }
        });
    assembly::run(Args::parse()?, "chassis", &layouts)
}
