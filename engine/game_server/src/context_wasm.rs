// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Minimal wasm32 replacement for `context.rs`. Only the parts of the arena context that the
//! game simulation itself needs are kept: the player repository and the bot repository.

use crate::bot::BotRepo;
use crate::game_service::GameArenaService;
use crate::player::PlayerRepo;
use core_protocol::id::ArenaId;

/// Things that go along with every instance of a [`GameArenaService`].
pub struct Context<G: GameArenaService> {
    pub arena_id: ArenaId,
    pub players: PlayerRepo<G>,
    pub(crate) bots: BotRepo<G>,
}

impl<G: GameArenaService> Context<G> {
    pub fn new(arena_id: ArenaId, bots: BotRepo<G>) -> Self {
        Context {
            arena_id,
            bots,
            players: PlayerRepo::new(),
        }
    }
}
