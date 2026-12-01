//! `smallm devices`: list where models can run.

use smallm::gpu::{DeviceKind, devices};

use crate::args::Args;
use crate::models::human_bytes;

pub fn help() -> String {
    "Usage: smallm devices\n\n\
     Lists the GPUs that models can run on, by the numbers that --device takes.\n"
        .to_string()
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    Args::parse(raw, &[])?;
    let devices = devices();
    if devices.is_empty() {
        println!("No GPU that models can run on.");
        return Ok(());
    }
    for (number, device) in (1..).zip(&devices) {
        let kind = match device.kind {
            DeviceKind::Card => "graphics card",
            DeviceKind::Integrated | DeviceKind::Unified => "integrated",
            DeviceKind::Cpu => "the CPU, as a GPU",
        };
        println!(
            "{number}  {}  ({kind}, {}, {} of {} free)",
            device.name,
            device.backend,
            human_bytes(device.available),
            human_bytes(device.memory)
        );
    }
    Ok(())
}
