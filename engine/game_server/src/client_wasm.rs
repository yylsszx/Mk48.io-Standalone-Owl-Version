// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Minimal wasm32 replacement for `client.rs`. The standalone (single-player) build runs the
//! game simulation inside the browser, so there are no real websocket clients, sessions,
//! metrics or rate limiters — only the per-client state the game logic itself touches.

use crate::game_service::GameArenaService;
use atomic_refcell::AtomicRefCell;
use core_protocol::dto::InvitationDto;
use core_protocol::name::PlayerAlias;
use std::fmt::{self, Debug, Formatter};

/// Data stored per client (a.k.a websocket a.k.a real player).
///
/// On wasm this is a reduced version of the native `PlayerClientData`: just the player's alias
/// and the game-specific client data (e.g. loaded terrain chunks).
pub struct PlayerClientData<G: GameArenaService> {
    /// Alias chosen by player.
    pub(crate) alias: PlayerAlias,
    /// Game specific client data.
    pub(crate) data: AtomicRefCell<G::ClientData>,
}

impl<G: GameArenaService> PlayerClientData<G> {
    /// Creates a local (in-page) client with the given alias.
    pub fn new_local(alias: PlayerAlias) -> Self {
        Self {
            alias,
            data: AtomicRefCell::new(G::ClientData::default()),
        }
    }
}

impl<G: GameArenaService> PlayerClientData<G> {
    pub(crate) fn invitation_accepted(&self) -> Option<&InvitationDto> {
        // No invitation system in standalone mode.
        None
    }

    /// Sets the local player's alias.
    pub fn set_alias(&mut self, alias: PlayerAlias) {
        self.alias = alias;
    }
}

impl<G: GameArenaService> Debug for PlayerClientData<G> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlayerClientData")
            .field("alias", &self.alias)
            .finish()
    }
}
