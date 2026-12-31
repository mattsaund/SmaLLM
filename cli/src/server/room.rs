//! Room for another model.
//!
//! A server may have more models loaded than the memory holds. The weights are read in place,
//! so the system drops those of one model to read those of another from the drive, and all of
//! them crawl. A model that does not fit on a graphics card any more runs there in part, which
//! takes several times as long. So before one is loaded, those go that nobody uses, the one
//! that rested longest first, until there is room. One that answers a request stays.
//!
//! llama.cpp's server does so for the memory of cards, with `--models-memory-margin`, and
//! Ollama's for both kinds.

use smallm::Session;
use smallm::gpu::{self, DeviceChoice, DeviceKind};
use smallm::memory;

use super::api::Server;
use super::hub::Hub;
use super::pool::Pool;
use crate::args::Args;
use crate::commands::{Loaded, load_model, session_config};
use crate::models;

/// Megabytes that stay free for the contexts of the models, if no option says how many.
pub const MARGIN: u64 = 256;

/// Where the weights of a model are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// In the memory of the computer, as pages of its file.
    Memory,
    /// On graphics cards.
    Cards,
}

impl Server {
    /// Bytes of the model's weights in a place.
    pub(super) fn weights_in(&self, place: Place) -> u64 {
        let all = self.model.file_size() as f64;
        let on_cards = self.pool.as_ref().map_or(0.0, Pool::on_gpus);
        let share = match place {
            Place::Memory => 1.0 - on_cards,
            Place::Cards => on_cards,
        };
        (all * share).round() as u64
    }
}

/// Loads the model whose file is at `path`, once `hub` has made room for it.
pub fn load(path: &str, args: &Args, hub: &Hub) -> Result<Loaded, String> {
    let margin = args.number("models-memory-margin")?.unwrap_or(MARGIN);
    if margin == 0 {
        return load_model(path, args);
    }
    let margin = margin.saturating_mul(1 << 20);
    let make_room_in_memory = || {
        let files = models::files(path.as_ref());
        let sizes = files.iter().filter_map(|file| file.metadata().ok());
        let needed = sizes.map(|file| file.len()).sum::<u64>();
        let needed = needed.saturating_add(margin);
        // Where the system does not say what is free, nothing goes.
        hub.make_room(Place::Memory, &|mapped| {
            memory::free_beside(mapped).is_none_or(|free| needed <= free)
        });
    };
    let config = session_config(args)?;
    let may_use_cards = match &config.device {
        DeviceChoice::Cpu => false,
        DeviceChoice::Auto => {
            let is_card = |kind: DeviceKind| matches!(kind, DeviceKind::Card | DeviceKind::Unified);
            gpu::devices().iter().any(|device| is_card(device.kind))
        }
        DeviceChoice::Devices(_) => true,
    };
    if !may_use_cards {
        make_room_in_memory();
        return load_model(path, args);
    }
    // Only a model that is open says what it takes on a card. Until then hardly anything of
    // it is read.
    let loaded = load_model(path, args)?;
    let fits = || Session::fits_on_gpus(&loaded.model, &config, margin);
    match fits() {
        None => make_room_in_memory(),
        Some(_) => hub.make_room(Place::Cards, &|_| fits() != Some(false)),
    }
    Ok(loaded)
}
