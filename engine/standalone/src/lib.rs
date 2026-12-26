// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Single-player mk48: drives the full game simulation (`server` crate's world) locally and
//! speaks the exact same wire protocol as the native multiplayer server, so the unmodified
//! game client can connect to it through an in-page websocket shim.
//!
//! Compiled natively (rlib) this is also the simulation backend for the headless RL trainer.

use common::protocol::Command;
use common::ticks::Ticks;
use core_protocol::dto::PlayerDto;
use core_protocol::id::{ArenaId, CohortId, PlayerId, SessionId};
use core_protocol::name::PlayerAlias;
use core_protocol::rpc::{ClientRequest, ClientUpdate, PlayerUpdate, Request, Update};
use game_server::bot::BotRepo;
use game_server::client::PlayerClientData;
use game_server::context::Context;
use game_server::game_service::GameArenaService;
use game_server::player::{PlayerData, PlayerRepo, PlayerTuple};
use server::noise;
use server::server::{ClientData, Server};
use std::collections::VecDeque;
use std::num::{NonZeroU32, NonZeroU64, NonZeroU8};
use std::sync::Arc;

/// Length of one simulation tick in seconds (matches `Server::TICK_PERIOD_SECS`).
pub const TICK_SECS: f32 = Ticks::PERIOD_SECS;

/// The brutal war system's escalation schedule: phase by match time (ticks).
/// Phase 0: patrol boats (0-2 min) — 1: destroyers (2-5 min) — 2: cruisers (5-10 min) —
/// 3: battleship & carrier fleets (10 min onward, forever).
pub fn war_phase_for_tick(tick: u64) -> u8 {
    if tick >= 6000 {
        3
    } else if tick >= 3000 {
        2
    } else if tick >= 1200 {
        1
    } else {
        0
    }
}

/// How the war escalation phase is determined.
#[derive(Clone, Copy)]
pub enum WarMode {
    /// Escalate by match time (the browser game).
    Escalate,
    /// Pin to a fixed phase (trainer episodes).
    Fixed(u8),
}

/// The standalone game: one local player (optionally AI-piloted) plus a population of
/// independently AI-controlled boats.
pub struct Standalone {
    war_mode: WarMode,
    service: Server,
    players: PlayerRepo<Server>,
    context: Context<Server>,
    bots: BotRepo<Server>,
    local: Arc<PlayerTuple<Server>>,
    local_id: PlayerId,
    local_client_data: ClientData,
    outbox: VecDeque<Vec<u8>>,
    accumulator: f32,
    bot_quota: usize,
    tick_count: u64,
}

impl Standalone {
    /// Creates a standalone game with `bot_quota` AI boats.
    pub fn new(bot_quota: usize) -> Self {
        // Same contract as the native server: initialize the terrain noise generator before
        // any world is created.
        noise::init();

        let bot_quota = bot_quota.clamp(4, 128);

        // World radius scales with population (mirrors native arena sizing), but the sea
        // should feel busy: size the world for roughly half the bot quota (~2x the density
        // of a hosted arena with the same number of ships).
        let world_players = (bot_quota / 2).max(20);
        let mut service = Server::new(world_players);

        // The local (human) player. PlayerId 1 is reserved for the offline solo player.
        let local_id = PlayerId::SOLO_OFFLINE;
        let alias = PlayerAlias::new_unsanitized("Player");
        let client = local_client(alias);
        let data = PlayerData::new(local_id, client);
        let local = Arc::new(PlayerTuple::new(data));

        // The canonical player repository (context's own copy stays empty/inert, so the
        // trainer never triggers native-only telemetry).
        let mut players = PlayerRepo::new();
        players.insert(local_id, Arc::clone(&local));
        service.player_joined(&local, &players);

        Self {
            war_mode: WarMode::Escalate,
            service,
            players,
            context: new_context(ArenaId(NonZeroU32::new(1).unwrap())),
            bots: BotRepo::new(bot_quota, bot_quota, 100),
            local,
            local_id,
            local_client_data: ClientData::default(),
            outbox: VecDeque::new(),
            accumulator: 0.0,
            bot_quota,
            tick_count: 0,
        }
    }

    /// Handles a decoded client request exactly like the native server would.
    pub fn request(&mut self, request: Request<Command>) {
        match request {
            Request::Game(command) => {
                // Mirrors ClientRepo::handle_game_command.
                let _ = self
                    .service
                    .player_command(command, &self.local, &self.players);
            }
            Request::Client(ClientRequest::SetAlias(alias)) => {
                #[cfg(target_arch = "wasm32")]
                if let Some(client) = self.local.borrow_player_mut().client_mut() {
                    client.set_alias(alias.clone());
                }
                self.send(Update::Client(ClientUpdate::AliasSet(alias)));
            }
            // No chat/teams/invitations/reports in standalone mode.
            _ => {}
        }
    }

    /// Sends the session bootstrap messages (equivalent of `ClientRepo::register`).
    fn begin_session(&mut self) {
        self.send(Update::Client(ClientUpdate::SessionCreated {
            arena_id: self.context.arena_id,
            cohort_id: CohortId(NonZeroU8::new(1).unwrap()),
            server_id: None,
            session_id: SessionId(NonZeroU64::new(1).unwrap()),
            player_id: self.local_id,
        }));

        self.send(Update::Player(PlayerUpdate::Updated {
            added: vec![PlayerDto {
                alias: PlayerAlias::new_unsanitized("Player"),
                moderator: false,
                player_id: self.local_id,
                team_captain: false,
                team_id: None,
            }]
            .into(),
            removed: Vec::new().into(),
            real_players: 1,
        }));
    }

    fn send(&mut self, update: Update<common::protocol::Update>) {
        match bincode::serialize(&update) {
            Ok(bytes) => self.outbox.push_back(bytes),
            Err(e) => log::error!("standalone: failed to encode update: {}", e),
        }
    }

    /// Encodes and sends a game update directly (used by the trainer-facing API).
    pub fn send_game_update(&mut self, update: common::protocol::Update) {
        self.send(Update::Game(update));
    }

    /// Advances the simulation by `dt_seconds` of real time, running at most `max_ticks`
    /// simulation ticks. Returns the number of ticks run.
    pub fn advance(&mut self, dt_seconds: f32, max_ticks: u32) -> u32 {
        // Clamp accumulated lag so background tabs don't fast-forward the game.
        self.accumulator = (self.accumulator + dt_seconds).min(10.0);

        let mut ticked = 0;
        while self.accumulator >= TICK_SECS && ticked < max_ticks {
            self.accumulator -= TICK_SECS;
            self.tick_once();
            ticked += 1;
        }
        ticked
    }

    /// Pops the next encoded server->client message, if any.
    pub fn poll(&mut self) -> Option<Vec<u8>> {
        self.outbox.pop_front()
    }

    /// Drops all outgoing messages (headless training doesn't need a client).
    pub fn discard_updates(&mut self) {
        self.outbox.clear();
    }

    /// Number of pending outgoing messages.
    pub fn pending(&self) -> usize {
        self.outbox.len()
    }

    /// Number of ticks simulated so far.
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Bot quota (for tooling/UI).
    pub fn bot_quota(&self) -> usize {
        self.bot_quota
    }

    /// Sets the war escalation mode (trainer pins a fixed phase per episode).
    pub fn set_war_mode(&mut self, mode: WarMode) {
        self.war_mode = mode;
        server::bot_nn::set_war_phase(match mode {
            WarMode::Escalate => war_phase_for_tick(self.tick_count),
            WarMode::Fixed(phase) => phase,
        });
    }

    /// The local player's tuple.
    pub fn local_player(&self) -> &Arc<PlayerTuple<Server>> {
        &self.local
    }

    /// One simulation tick, replicating `game_server::context_service::ContextService::update`
    /// minus all the networking/metrics/leaderboard machinery.
    fn tick_once(&mut self) {
        self.tick_count += 1;

        if self.tick_count == 1 {
            self.begin_session();
        }

        // Advance the war escalation phase.
        let phase = match self.war_mode {
            WarMode::Escalate => war_phase_for_tick(self.tick_count),
            WarMode::Fixed(phase) => phase,
        };
        server::bot_nn::set_war_phase(phase);

        // Spawn/de-spawn bots to meet the quota.
        self.bots.update_count(&mut self.service, &mut self.players);

        // Update game logic.
        self.service.tick(&mut self.context);

        // Update the (single) client with game state.
        if let Some(update) =
            self.service
                .get_game_update(&self.local, &mut self.local_client_data, &self.players)
        {
            self.send(Update::Game(update));
        }

        // Update bots.
        self.bots.update(&self.service, &self.players);

        // Post-update game logic.
        self.service.post_update(&mut self.context);

        // Bot commands/joining/leaving (postponed like the native server does).
        self.bots.post_update(&mut self.service, &self.players);
    }

    /// Read-only access to the simulation (used by the trainer).
    pub fn service(&self) -> &Server {
        &self.service
    }

    /// Mutable access to the simulation (used by the trainer).
    pub fn service_mut(&mut self) -> &mut Server {
        &mut self.service
    }
}

/// Creates the client data for the local player.
///
/// In the browser the local player has a (stub) client so their alias renders; natively (the
/// headless trainer) the local player is client-less, exactly like a bot.
#[cfg(target_arch = "wasm32")]
fn local_client(alias: PlayerAlias) -> Option<Box<PlayerClientData<Server>>> {
    Some(Box::new(PlayerClientData::new_local(alias)))
}

#[cfg(not(target_arch = "wasm32"))]
fn local_client(_alias: PlayerAlias) -> Option<Box<PlayerClientData<Server>>> {
    None
}

/// Builds an (inert) arena context for the simulation.
#[cfg(not(target_arch = "wasm32"))]
fn new_context(arena_id: ArenaId) -> Context<Server> {
    use server_util::rate_limiter::RateLimiterProps;
    Context::new(
        arena_id,
        BotRepo::new(0, 0, 100),
        None,
        None,
        RateLimiterProps::no_limit(),
    )
}

#[cfg(target_arch = "wasm32")]
fn new_context(arena_id: ArenaId) -> Context<Server> {
    Context::new(arena_id, BotRepo::new(0, 0, 100))
}

/// wasm32 bindings: loaded by `standalone-socket.js` from the game page.
#[cfg(target_arch = "wasm32")]
pub mod wasm {
    use super::*;
    use wasm_bindgen::prelude::*;

    /// A standalone game instance bound to the page's fake websocket.
    #[wasm_bindgen]
    pub struct StandaloneGame {
        inner: Standalone,
    }

    #[wasm_bindgen]
    impl StandaloneGame {
        /// Creates a game with the given number of AI boats.
        #[wasm_bindgen(constructor)]
        pub fn new(bots: usize) -> StandaloneGame {
            StandaloneGame {
                inner: Standalone::new(bots),
            }
        }

        /// Handles a client request (bincode-encoded `Request<Command>`).
        pub fn request(&mut self, data: &[u8]) -> bool {
            match bincode::deserialize::<Request<Command>>(data) {
                Ok(request) => {
                    self.inner.request(request);
                    true
                }
                Err(e) => {
                    log::error!("standalone: failed to decode request: {}", e);
                    false
                }
            }
        }

        /// Advances the simulation by `dt_seconds`.
        pub fn advance(&mut self, dt_seconds: f32) {
            // Cap catch-up to one second of simulation per call.
            self.inner.advance(dt_seconds, (1.0 / TICK_SECS) as u32);
        }

        /// Pops the next bincode-encoded `Update<common::protocol::Update>`, if any.
        pub fn poll(&mut self) -> Option<Vec<u8>> {
            self.inner.poll()
        }

        /// Number of pending outgoing messages.
        pub fn pending(&self) -> usize {
            self.inner.pending()
        }
    }

    /// Switches enemy ship brains: 0 = neural network (default), 1 = classic heuristic.
    #[wasm_bindgen]
    pub fn set_bot_mode(mode: u8) {
        server::bot_nn::set_bot_mode(mode);
    }

    /// Current enemy ship brain mode (0 = neural, 1 = heuristic).
    #[wasm_bindgen]
    pub fn bot_mode() -> u8 {
        server::bot_nn::bot_mode()
    }

    /// Generation of the embedded pre-trained policy checkpoint (0 = none loaded).
    #[wasm_bindgen]
    pub fn nn_checkpoint_generation() -> u32 {
        server::bot_nn::checkpoint_generation()
    }

    /// Current war escalation phase (0-3).
    #[wasm_bindgen]
    pub fn war_phase() -> u8 {
        server::bot_nn::war_phase()
    }

    /// Current war escalation phase name.
    #[wasm_bindgen]
    pub fn war_phase_name() -> String {
        match server::bot_nn::war_phase() {
            0 => String::from("PATROL BOATS"),
            1 => String::from("DESTROYER FLEETS"),
            2 => String::from("CRUISER SQUADRONS"),
            _ => String::from("BATTLESHIP ARMADA"),
        }
    }
}
