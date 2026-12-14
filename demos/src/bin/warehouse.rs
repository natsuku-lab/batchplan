//! Carry a loaded tote past a crossing cart. Add the parked comparison with a count of two.
//!
//!   cargo run --release --bin warehouse -- 2 --save warehouse.rrd

use anyhow::Result;
use batchplan_demos::{Args, taku};

fn main() -> Result<()> {
    taku::warehouse(Args::parse()?)
}
