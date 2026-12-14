//! Deliver six rolls when another pan arrives on the preferred shelf.
//!
//!   cargo run --release --bin last_tray -- 3 --save last_tray.rrd

use anyhow::Result;
use batchplan_demos::{Args, taku};

fn main() -> Result<()> {
    taku::last_tray(Args::parse()?)
}
