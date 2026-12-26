// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! AI pilot for the player's own ship.
//!
//! Modes (selected from the AI panel, persisted by ai-bridge.js):
//! - `manual`      — you steer (default; the pilot stays dormant).
//! - `nn`          — the same pre-trained, self-improving policy family that drives the
//!                   enemy fleet, running client-side on your own view of the game.
//! - `llm`         — a remote OpenAI-compatible chat model (endpoint+key+model in the panel)
//!                   chooses high-level intents; the pilot executes them.
//! - `local-model` — an open-source small model (SmolLM2-135M-Instruct via transformers.js)
//!                   downloaded on demand and run locally in the browser, same intent API.

use crate::game::Mk48Game;
use client_util::context::Context;
use common::angle::Angle;
use common::contact::{Contact, ContactTrait};
use common::entity::{EntityData, EntityKind, EntitySubKind};
use common::guidance::Guidance;
use common::protocol::{Command, Control, Fire};
use common::terrain::Terrain;
use core_protocol::id::PlayerId;
use glam::Vec2;
use rl::agent::{Agent, Checkpoint, LearnConfig};
use rl::obs::{self, Action, ContactKind, ObsContact, ObsSelf};
use rl::rng::Rng;

/// The pre-trained policy population (same file the enemy fleet uses).
static CHECKPOINT: &[u8] = include_bytes!("../../rl/checkpoints/best.bincode");

const TERRAIN_RAY_STEPS: usize = 6;

/// High-level intents an LLM / local model can choose between.
#[derive(Clone, Copy, PartialEq)]
enum Intent {
    Engage,
    Kite,
    Retreat,
    OpenWater,
    Collect,
    Dive,
    Surface,
    Defensive,
}

impl Intent {
    const CHOICES: [&'static str; 8] = [
        "A engage the nearest enemy",
        "B keep distance and fight from range",
        "C retreat away from enemies",
        "D steer to open water",
        "E collect coins",
        "F dive (submarines only)",
        "G surface (submarines only)",
        "H hold position and defend",
    ];

    fn parse(letter: &str) -> Option<Intent> {
        Some(match letter.trim().to_uppercase().as_str() {
            "A" => Intent::Engage,
            "B" => Intent::Kite,
            "C" => Intent::Retreat,
            "D" => Intent::OpenWater,
            "E" => Intent::Collect,
            "F" => Intent::Dive,
            "G" => Intent::Surface,
            "H" => Intent::Defensive,
            _ => return None,
        })
    }
}

/// What a pilot script can return: a high-level intent letter, or direct steering.
enum ScriptAction {
    Intent(Intent),
    Steer {
        bearing_deg: f32,
        throttle: f32,
        fire: bool,
        submerge: Option<bool>,
    },
}

/// Parses a script decision: either an intent letter ('A'-'H') or a JSON object
/// `{steerToBearing: degrees, throttle: 0..1, fire: bool, submerge: bool?}`.
fn parse_script_result(result: &str) -> Option<ScriptAction> {
    let trimmed = result.trim();
    if trimmed.starts_with('{') {
        let value: serde_json::Value = serde_json::from_str(trimmed).ok()?;
        let object = value.as_object()?;
        let bearing_deg = object.get("steerToBearing").and_then(|v| v.as_f64())?;
        let throttle = object.get("throttle").and_then(|v| v.as_f64()).unwrap_or(0.7);
        let fire = object.get("fire").and_then(|v| v.as_bool()).unwrap_or(false);
        let submerge = object.get("submerge").and_then(|v| v.as_bool());
        return Some(ScriptAction::Steer {
            bearing_deg: bearing_deg as f32,
            throttle: throttle as f32,
            fire,
            submerge,
        });
    }
    Intent::parse(trimmed).map(ScriptAction::Intent)
}

/// Pilot mode as configured from the AI panel.
#[derive(Clone, Copy, PartialEq)]
pub enum PilotMode {
    Manual,
    Nn,
    Llm,
    LocalModel,
    Script,
}

/// One visible contact, normalized for both the policy observation and intent execution.
struct Sight {
    obs: ObsContact,
    distance_squared: f32,
    contact: Contact,
}

pub struct AiPilot {
    mode: PilotMode,
    nn: Option<Agent>,
    intent: Option<Intent>,
    decision_cooldown: f32,
    request_pending: bool,
    heading_target: Angle,
    /// Whether heading_target was initialized from the boat's actual heading.
    steered_yet: bool,
    velocity_fraction: f32,
    submerge: bool,
    learn: LearnConfig,
}

impl Default for AiPilot {
    fn default() -> Self {
        Self {
            mode: PilotMode::Manual,
            nn: None,
            intent: None,
            decision_cooldown: 0.0,
            request_pending: false,
            heading_target: Angle::ZERO,
            steered_yet: false,
            velocity_fraction: 0.7,
            submerge: false,
            learn: LearnConfig::default(),
        }
    }
}

impl AiPilot {
    /// Seconds between policy decisions.
    const NN_DECISION_PERIOD: f32 = 0.5;
    /// Seconds between LLM/local-model intent requests.
    const INTENT_PERIOD: f32 = 1.4;
    /// Desired standoff distance for the kite intent (meters).
    const KITE_DISTANCE: f32 = 900.0;
    /// Seconds between script-mode executions of the current intent.
    const SCRIPT_EXECUTE_PERIOD: f32 = 0.25;

    pub fn set_mode(&mut self, mode: PilotMode) {
        if self.mode != mode {
            self.mode = mode;
            self.intent = None;
            self.request_pending = false;
            self.nn = None;
        }
    }

    pub fn mode(&self) -> PilotMode {
        self.mode
    }

    fn ensure_nn(&mut self) {
        if self.nn.is_some() {
            return;
        }
        let mut policy = None;
        if let Some(checkpoint) = Checkpoint::from_bytes(CHECKPOINT) {
            if checkpoint.obs_dim == obs::OBS_DIM && checkpoint.action_count == obs::ACTION_COUNT {
                policy = checkpoint.policy(0); // best first
            }
        }
        self.nn = Some(match policy {
            Some(policy) => Agent::new(policy, 0xA11CE),
            None => Agent::random(0xA11CE),
        });
    }

    fn health_of(contact: &Contact, data: &EntityData) -> f32 {
        1.0f32.min((1.0 - contact.damage().to_secs() / data.max_health().to_secs()).max(0.0))
    }

    /// Called every frame from the game tick.
    pub fn update(&mut self, dt: f32, context: &mut Context<Mk48Game>) {
        if let Some(mode) = bridge_mode() {
            self.set_mode(mode);
        }
        if self.mode == PilotMode::Manual {
            return;
        }

        let (own, data) = match context
            .state
            .game
            .player_contact()
            .and_then(|c| c.entity_type().map(|t| (c.clone(), t.data())))
        {
            Some(pair) => pair,
            None => return,
        };

        // --- collect the view ---
        let own_position = own.transform().position;
        let own_velocity = own.transform().velocity.to_mps() * own.transform().direction.to_vec();

        let mut sights: Vec<Sight> = Vec::new();
        for interp in context.state.game.contacts.values() {
            let contact = interp.model.clone();
            if contact.id() == own.id() {
                continue;
            }
            let entity_type = match contact.entity_type() {
                Some(entity_type) => entity_type,
                None => continue,
            };
            let contact_data = entity_type.data();
            let delta = contact.transform().position - own_position;
            let dist_sq = delta.length_squared();
            let friendly = contact
                .player_id()
                .map(|id| id == PlayerId::SOLO_OFFLINE)
                .unwrap_or(true);
            let speed = contact.transform().velocity.to_mps();
            let dir = contact.transform().direction.to_vec();
            let mut obs_contact = ObsContact {
                dx: delta.x,
                dy: delta.y,
                vx: speed * dir.x - own_velocity.x,
                vy: speed * dir.y - own_velocity.y,
                radius: contact_data.radius,
                kind: map_kind(contact_data),
                level: contact_data.level,
                friend: friendly,
                submerged: contact.altitude().is_submerged(),
                airborne: contact.altitude().is_airborne(),
                health: 1.0,
            };
            if contact_data.kind == EntityKind::Boat {
                obs_contact.health = Self::health_of(&contact, contact_data);
            }
            sights.push(Sight {
                obs: obs_contact,
                distance_squared: dist_sq,
                contact,
            });
        }
        sights.sort_by(|a, b| {
            a.distance_squared
                .partial_cmp(&b.distance_squared)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // --- terrain rays ---
        let terrain_dist = terrain_rays(
            &context.state.game.terrain,
            own_position,
            context.state.game.world_radius,
            data.length.max(1.0),
        );

        // Initialize steering from the boat's actual heading (not "north").
        if !self.steered_yet {
            self.steered_yet = true;
            self.heading_target = own.transform().direction;
        }

        // --- decide ---
        self.decision_cooldown -= dt;
        match self.mode {
            PilotMode::Manual => unreachable!(),
            PilotMode::Script => {
                // The editable script (AI panel) decides: a letter intent like the LLM, or a
                // direct {steerToBearing, throttle, fire} object for full control.
                //
                // Empty decisions (script errors / not-yet-run) must NOT reset the request
                // cycle, or the pilot would never ask the script again.
                if let Some(result) = bridge_take_decision() {
                    let result = result.trim();
                    if !result.is_empty() {
                        match parse_script_result(result) {
                            Some(ScriptAction::Intent(intent)) => {
                                self.intent = Some(intent);
                            }
                            Some(ScriptAction::Steer {
                                bearing_deg,
                                throttle,
                                fire,
                                submerge,
                            }) => {
                                self.heading_target = Angle::from_degrees(bearing_deg);
                                self.velocity_fraction = throttle.clamp(0.0, 1.0);
                                if let Some(submerge) = submerge {
                                    if data.sub_kind == EntitySubKind::Submarine {
                                        self.submerge = submerge;
                                    }
                                }
                                self.send_control(&own, data, fire, None, context);
                            }
                            None => {}
                        }
                        self.decision_cooldown = Self::NN_DECISION_PERIOD;
                    }
                }

                if self.decision_cooldown <= 0.0 {
                    self.decision_cooldown = Self::NN_DECISION_PERIOD;
                    let obs_json = self.situation_json(
                        &own,
                        data,
                        &sights,
                        &terrain_dist,
                        context.state.game.world_radius,
                    );
                    bridge_request_script(&obs_json);
                }

                if let Some(intent) = self.intent {
                    self.apply_intent(intent, &own, data, &sights, &terrain_dist, context);
                }
            }
            PilotMode::Nn => {
                if self.decision_cooldown <= 0.0 {
                    self.decision_cooldown = Self::NN_DECISION_PERIOD;
                    self.ensure_nn();

                    let obs_contacts: Vec<ObsContact> =
                        sights.iter().take(obs::MAX_CONTACTS).map(|s| s.obs).collect();
                    let self_state = ObsSelf {
                        health: Self::health_of(&own, data),
                        speed: own.transform().velocity.to_mps(),
                        max_speed: data.speed.to_mps(),
                        heading: own.transform().direction.to_radians(),
                        velocity_target: data.speed.to_mps() * self.velocity_fraction,
                        submerged: own.altitude().is_submerged(),
                        is_submarine: data.sub_kind == EntitySubKind::Submarine,
                        border_distance: (context.state.game.world_radius - own_position.length())
                            .max(0.0),
                        world_radius: context.state.game.world_radius,
                    };
                    let observation = obs::encode(&self_state, &obs_contacts, &terrain_dist);
                    let (index, _) = self.nn.as_mut().unwrap().act(&observation, &self.learn);
                    let action = Action::ALL[index.min(Action::ALL.len() - 1)];

                    self.heading_target =
                        self.heading_target + Angle::from_radians(action.heading_delta());
                    if let Some(fraction) = action.velocity_fraction() {
                        self.velocity_fraction = fraction;
                    }
                    if let Some(submerge) = action.wants_submerge() {
                        if data.sub_kind == EntitySubKind::Submarine {
                            self.submerge = submerge;
                        }
                    }
                    let fire = action.wants_fire().unwrap_or(false);
                    self.send_control(&own, data, fire, None, context);
                }
            }
            PilotMode::Llm | PilotMode::LocalModel => {
                // Consume a fresh decision, then ask for the next one.
                if let Some(letter) = bridge_take_decision() {
                    self.intent = Intent::parse(&letter);
                    self.request_pending = false;
                } else if !self.request_pending && self.decision_cooldown <= 0.0 {
                    self.decision_cooldown = Self::INTENT_PERIOD;
                    self.request_pending = true;
                    let prompt = self.describe_situation(&own, data, &sights);
                    bridge_request_decision(&prompt, self.mode == PilotMode::LocalModel);
                }

                if let Some(intent) = self.intent {
                    if self.decision_cooldown <= 0.0 {
                        self.decision_cooldown = Self::NN_DECISION_PERIOD;
                        self.apply_intent(intent, &own, data, &sights, &terrain_dist, context);
                    }
                }
            }
        }
    }

    /// Executes a high-level intent (LLM / local model mode).
    fn apply_intent(
        &mut self,
        intent: Intent,
        own: &Contact,
        data: &EntityData,
        sights: &[Sight],
        terrain_dist: &[f32; obs::TERRAIN_RAYS],
        context: &mut Context<Mk48Game>,
    ) {
        let own_position = own.transform().position;
        let nearest_enemy = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Boat && !s.obs.friend)
            .map(|s| (Vec2::new(s.obs.dx, s.obs.dy), &s.contact))
            .min_by(|a, b| {
                a.0.length_squared()
                    .partial_cmp(&b.0.length_squared())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        let nearest_coin = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Collectible)
            .map(|s| Vec2::new(s.obs.dx, s.obs.dy))
            .min_by(|a, b| {
                a.length_squared()
                    .partial_cmp(&b.length_squared())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        let mut fire = false;

        match intent {
            Intent::Engage => {
                if let Some((delta, _)) = nearest_enemy {
                    self.heading_target = Angle::from(delta);
                    self.velocity_fraction = 0.9;
                    fire = true;
                }
            }
            Intent::Kite => {
                if let Some((delta, _)) = nearest_enemy {
                    let distance = delta.length();
                    let radial = if distance > 1.0 { delta / distance } else { Vec2::X };
                    let tangential = Vec2::new(-radial.y, radial.x);
                    let keep = distance - Self::KITE_DISTANCE;
                    let radial_bias = keep.signum() * (keep.abs() / 500.0).min(1.0);
                    self.heading_target = Angle::from(radial * radial_bias + tangential);
                    self.velocity_fraction = 0.8;
                    fire = true;
                }
            }
            Intent::Retreat => {
                if let Some((delta, _)) = nearest_enemy {
                    self.heading_target = Angle::from(-delta);
                    self.velocity_fraction = 1.0;
                }
            }
            Intent::OpenWater => {
                // Decisively steer away from the NEAREST land ray; when surrounded (e.g.
                // beached), a summed repulsion vector cancels out and the ship never escapes.
                let mut closest = (f32::MAX, Vec2::ZERO);
                for (i, dist) in terrain_dist.iter().enumerate() {
                    if *dist < closest.0 {
                        let direction = Angle::from_radians(
                            i as f32 * (std::f32::consts::TAU / obs::TERRAIN_RAYS as f32),
                        )
                        .to_vec();
                        closest = (*dist, direction);
                    }
                }
                let border_distance = (context.state.game.world_radius
                    - own_position.length())
                    .max(0.0);
                if closest.0 < 4.0 {
                    // Away from the nearest land, plus away from the border if it's close.
                    let mut steer = -closest.1;
                    if border_distance < 400.0 {
                        steer -= own_position / own_position.length().max(1.0);
                    }
                    if steer.length_squared() > 1e-6 {
                        self.heading_target = Angle::from(steer);
                    }
                    self.velocity_fraction = 1.0;
                } else if border_distance < 400.0 {
                    // Open water near the border: head back toward the fight.
                    self.heading_target = Angle::from(-own_position);
                    self.velocity_fraction = 0.9;
                } else {
                    self.velocity_fraction = 0.8;
                }
            }
            Intent::Collect => {
                if let Some(delta) = nearest_coin {
                    self.heading_target = Angle::from(delta);
                    self.velocity_fraction = 0.8;
                } else {
                    self.heading_target = Angle::from(own_position);
                    self.velocity_fraction = 0.6;
                }
            }
            Intent::Dive => {
                if data.sub_kind == EntitySubKind::Submarine {
                    self.submerge = true;
                }
            }
            Intent::Surface => {
                self.submerge = false;
            }
            Intent::Defensive => {
                self.velocity_fraction = 0.4;
                if let Some((delta, _)) = nearest_enemy {
                    self.heading_target = Angle::from(-delta);
                    fire = delta.length() < 600.0;
                }
            }
        }

        self.send_control(own, data, fire, None, context);
    }

    /// Sends the current control state, aiming/firing at the best solution when `fire`.
    fn send_control(
        &mut self,
        own: &Contact,
        data: &EntityData,
        fire: bool,
        aim: Option<Vec2>,
        context: &mut Context<Mk48Game>,
    ) {
        let health = Self::health_of(own, data);

        let mut fire_command = None;
        let mut aim_target = aim;
        if fire {
            let enemies: Vec<Contact> = sights_enemies(context);
            if let Some((index, aim_pos, _)) = best_firing_solution_client(own, data, &enemies) {
                fire_command = Some(Fire {
                    armament_index: index,
                });
                aim_target = Some(aim_pos);
            }
        }

        context.send_to_game(Command::Control(Control {
            guidance: Some(Guidance {
                direction_target: self.heading_target,
                velocity_target: data.speed * self.velocity_fraction,
            }),
            submerge: self.submerge,
            aim_target,
            active: health >= 0.5,
            fire: fire_command,
            pay: None,
            hint: None,
        }));
    }

    /// Machine-readable situation for the pilot script (JSON).
    fn situation_json(
        &self,
        own: &Contact,
        data: &EntityData,
        sights: &[Sight],
        terrain_dist: &[f32; obs::TERRAIN_RAYS],
        world_radius: f32,
    ) -> String {
        let own_position = own.transform().position;
        let enemies: Vec<serde_json::Value> = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Boat && !s.obs.friend)
            .take(6)
            .map(|s| {
                let delta = Vec2::new(s.obs.dx, s.obs.dy);
                serde_json::json!({
                    "bearing": Angle::from(delta).to_degrees(),
                    "dist": delta.length(),
                    "level": s.obs.level,
                    "health": s.obs.health,
                })
            })
            .collect();
        let coins: Vec<serde_json::Value> = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Collectible)
            .take(6)
            .map(|s| {
                let delta = Vec2::new(s.obs.dx, s.obs.dy);
                serde_json::json!({
                    "bearing": Angle::from(delta).to_degrees(),
                    "dist": delta.length(),
                })
            })
            .collect();
        let terrain: Vec<f32> = terrain_dist.to_vec();

        serde_json::json!({
            "heading": own.transform().direction.to_degrees(),
            "speed": own.transform().velocity.to_mps(),
            "maxSpeed": data.speed.to_mps(),
            "health": Self::health_of(own, data),
            "weaponsReady": own.reloads().iter().filter(|r| **r).count(),
            "isSub": data.sub_kind == EntitySubKind::Submarine,
            "submerged": own.altitude().is_submerged(),
            "borderDist": (world_radius - own_position.length()).max(0.0),
            "enemies": enemies,
            "coins": coins,
            "terrain": terrain,
        })
        .to_string()
    }

    /// Compact situation description for LLM/local-model prompts.
    fn describe_situation(&self, own: &Contact, data: &EntityData, sights: &[Sight]) -> String {
        let mut prompt = String::with_capacity(600);
        let health = Self::health_of(own, data);
        let speed = own.transform().velocity.to_mps();
        prompt.push_str(&format!(
            "You command a {} level {}. Your speed {}/{} m/s, health {:.0}%{}. ",
            own.entity_type().map(|t| t.as_str()).unwrap_or("boat"),
            data.level,
            speed,
            data.speed.to_mps() as u32,
            health * 100.0,
            if data.sub_kind == EntitySubKind::Submarine {
                if own.altitude().is_submerged() {
                    ", submerged"
                } else {
                    ", surfaced"
                }
            } else {
                ""
            }
        ));

        let enemies: Vec<&Sight> = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Boat && !s.obs.friend)
            .take(3)
            .collect();
        if enemies.is_empty() {
            prompt.push_str("No enemies visible. ");
        } else {
            prompt.push_str("Enemies: ");
            for sight in enemies {
                let delta = Vec2::new(sight.obs.dx, sight.obs.dy);
                prompt.push_str(&format!(
                    "{} lvl {} at {}m bearing {}deg health {:.0}%; ",
                    sight.contact.entity_type().map(|t| t.as_str()).unwrap_or("?"),
                    sight.obs.level,
                    delta.length() as u32,
                    Angle::from(delta).to_degrees() as i32,
                    sight.obs.health * 100.0
                ));
            }
        }

        let coins: Vec<&Sight> = sights
            .iter()
            .filter(|s| s.obs.kind == ContactKind::Collectible)
            .collect();
        if let Some(nearest) = coins.iter().min_by(|a, b| {
            a.distance_squared
                .partial_cmp(&b.distance_squared)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let delta = Vec2::new(nearest.obs.dx, nearest.obs.dy);
            prompt.push_str(&format!(
                "{} coins visible, nearest {}m. ",
                coins.len(),
                delta.length() as u32
            ));
        }

        let ready = own.reloads().iter().filter(|r| **r).count();
        prompt.push_str(&format!(
            "Weapons ready: {}/{}. Choose: ",
            ready,
            data.armaments.len()
        ));
        for choice in Intent::CHOICES.iter() {
            prompt.push_str(choice);
            prompt.push(';');
        }
        prompt.push_str(" Reply with only the letter.");
        prompt
    }
}

/// Collects enemy boat contacts from the current game state.
fn sights_enemies(context: &Context<Mk48Game>) -> Vec<Contact> {
    let own_id = context.state.game.entity_id;
    context
        .state
        .game
        .contacts
        .values()
        .filter(|interp| {
            own_id.map(|oid| interp.model.id() != oid).unwrap_or(true)
                && interp
                    .model
                    .entity_type()
                    .map(|t| t.data().kind == EntityKind::Boat)
                    .unwrap_or(false)
                && interp
                    .model
                    .player_id()
                    .map(|id| id != PlayerId::SOLO_OFFLINE)
                    .unwrap_or(false)
        })
        .map(|interp| interp.model.clone())
        .collect()
}

/// Terrain proximity rays around the player (shared with the enemy fleet's encoding).
fn terrain_rays(
    terrain: &Terrain,
    position: Vec2,
    world_radius: f32,
    hull_length: f32,
) -> [f32; obs::TERRAIN_RAYS] {
    let mut rays = [0.0f32; obs::TERRAIN_RAYS];
    for (i, ray) in rays.iter_mut().enumerate() {
        let direction =
            Angle::from_radians(i as f32 * (std::f32::consts::TAU / obs::TERRAIN_RAYS as f32));
        for step in 1..=TERRAIN_RAY_STEPS {
            let probe = position + direction.to_vec() * (hull_length * step as f32);
            let land = probe.length_squared() > world_radius.powi(2)
                || terrain
                    .sample(probe)
                    .unwrap_or(common::altitude::Altitude::MIN)
                    >= common::terrain::SAND_LEVEL;
            if land {
                *ray = step as f32;
                break;
            }
        }
    }
    rays
}

fn map_kind(data: &EntityData) -> ContactKind {
    match data.kind {
        EntityKind::Boat => ContactKind::Boat,
        EntityKind::Weapon => ContactKind::Weapon,
        EntityKind::Aircraft => ContactKind::Aircraft,
        EntityKind::Collectible => ContactKind::Collectible,
        EntityKind::Obstacle => ContactKind::Obstacle,
        EntityKind::Decoy => ContactKind::Decoy,
        _ => ContactKind::Other,
    }
}

/// Client-side firing solution (mirrors the server-side heuristic).
fn best_firing_solution_client(
    own: &Contact,
    data: &EntityData,
    enemies: &[Contact],
) -> Option<(u8, Vec2, Angle)> {
    let mut best = None;
    let reloads = own.reloads();
    for enemy in enemies {
        let enemy_type = match enemy.entity_type() {
            Some(enemy_type) => enemy_type,
            None => continue,
        };
        let enemy_data = enemy_type.data();
        for (i, armament) in data.armaments.iter().enumerate() {
            if !reloads.get(i).map(|reloaded| *reloaded).unwrap_or(false) {
                continue;
            }
            let armament_data = armament.entity_type.data();
            if !matches!(
                armament_data.kind,
                EntityKind::Weapon | EntityKind::Aircraft | EntityKind::Decoy
            ) {
                continue;
            }
            let relevant = match enemy_data.kind {
                EntityKind::Aircraft | EntityKind::Weapon => {
                    if enemy.altitude().is_airborne() {
                        armament_data.sub_kind == EntitySubKind::Sam
                    } else {
                        false
                    }
                }
                EntityKind::Boat => {
                    if enemy.altitude().is_submerged() {
                        matches!(
                            armament_data.sub_kind,
                            EntitySubKind::Torpedo
                                | EntitySubKind::Plane
                                | EntitySubKind::Heli
                                | EntitySubKind::DepthCharge
                                | EntitySubKind::RocketTorpedo
                        )
                    } else {
                        matches!(
                            armament_data.sub_kind,
                            EntitySubKind::Torpedo
                                | EntitySubKind::Plane
                                | EntitySubKind::Heli
                                | EntitySubKind::DepthCharge
                                | EntitySubKind::Rocket
                                | EntitySubKind::Missile
                                | EntitySubKind::Shell
                        )
                    }
                }
                _ => false,
            };
            if !relevant {
                continue;
            }
            let transform = *own.transform() + data.armament_transform(own.turrets(), i);
            let angle = Angle::from(enemy.transform().position - transform.position);
            let mut angle_diff = (angle - transform.direction).abs();
            if armament.vertical
                || matches!(armament_data.kind, EntityKind::Aircraft | EntityKind::Decoy)
            {
                angle_diff = Angle::ZERO;
            }
            if angle_diff > Angle::from_degrees(60.0) {
                continue;
            }
            if angle_diff < best.map(|b: (u8, Vec2, Angle)| b.2).unwrap_or(Angle::MAX) {
                best = Some((i as u8, enemy.transform().position, angle_diff));
            }
        }
    }
    best
}

// --- JS bridge (ai-bridge.js) ---

fn bridge() -> Option<js_sys::Object> {
    use wasm_bindgen::{JsCast, JsValue};
    let window = web_sys::window()?;
    let value = js_sys::Reflect::get(&window.into(), &js_sys::JsString::from("__mk48Ai")).ok()?;
    value.dyn_into::<js_sys::Object>().ok()
}

/// Reads the pilot mode the AI panel currently has selected.
fn bridge_mode() -> Option<PilotMode> {
    let bridge = bridge()?;
    let mode = js_sys::Reflect::get(&bridge, &js_sys::JsString::from("mode")).ok()?;
    let mode = mode.as_string()?;
    Some(match mode.as_str() {
        "nn" => PilotMode::Nn,
        "llm" => PilotMode::Llm,
        "local-model" => PilotMode::LocalModel,
        "script" => PilotMode::Script,
        _ => PilotMode::Manual,
    })
}

/// Takes the latest decision letter from the bridge, if one is ready.
fn bridge_take_decision() -> Option<String> {
    use wasm_bindgen::{JsCast, JsValue};
    let bridge = bridge()?;
    let take = js_sys::Reflect::get(&bridge, &js_sys::JsString::from("take")).ok()?;
    let take = take.dyn_into::<js_sys::Function>().ok()?;
    let result = take.call0(&bridge).ok()?;
    result.as_string()
}

/// Asks the bridge for a new decision (asynchronous; the result arrives via take()).
fn bridge_request_decision(prompt: &str, local_model: bool) {
    use wasm_bindgen::{JsCast, JsValue};
    let bridge = match bridge() {
        Some(bridge) => bridge,
        None => return,
    };
    let request = match js_sys::Reflect::get(&bridge, &js_sys::JsString::from("request")) {
        Ok(request) => request,
        Err(_) => return,
    };
    let request = match request.dyn_into::<js_sys::Function>() {
        Ok(request) => request,
        Err(_) => return,
    };
    let _ = request.call2(
        &bridge,
        &js_sys::JsString::from(prompt).into(),
        &JsValue::from_bool(local_model),
    );
}

/// Asks the pilot script for a decision (runs synchronously in JS; result via take()).
fn bridge_request_script(obs_json: &str) {
    use wasm_bindgen::JsCast;
    let bridge = match bridge() {
        Some(bridge) => bridge,
        None => return,
    };
    let script = match js_sys::Reflect::get(&bridge, &js_sys::JsString::from("script")) {
        Ok(script) => script,
        Err(_) => return,
    };
    let script = match script.dyn_into::<js_sys::Function>() {
        Ok(script) => script,
        Err(_) => return,
    };
    let _ = script.call1(&bridge, &js_sys::JsString::from(obs_json).into());
}
