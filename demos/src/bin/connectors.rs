//! Five headers go from a tray to a nest, under the dispenser, then to the output tray.
//! Change finger thickness or guide spacing to test the room to open after placement.
//!
//!   cargo run --release --bin connectors
//!   cargo run --release --bin connectors -- 3 --cpu --save connectors.rrd

use anyhow::Result;
use batchplan_demos::Args;
use batchplan_demos::assembly::{self, Layout};

fn main() -> Result<()> {
    let layouts = [
        (3, 32, 0),
        (7, 32, 0),
        (7, 40, 0),
        (3, 40, 0),
        (3, 32, 89),
        (3, 32, 90),
    ]
    .map(|(finger_mm, guide_mm, feed_mm)| Layout::Connectors {
        feed_mm,
        finger_mm,
        guide_mm,
    });
    assembly::run(Args::parse()?, "connectors", &layouts)
}
