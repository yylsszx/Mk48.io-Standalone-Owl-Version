// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared observation/action encoding for mk48 ship policies.
//!
//! The same encoding is used by (a) server-side NN bots, (b) the client's AI-pilot for the
//! player's own boat, and (c) the headless trainer. Callers normalize their own view (a
//! `CompleteRef` on the server, `Contact`s on the client) into these plain structs.

/// Number of nearest contacts encoded in the observation.
pub const MAX_CONTACTS: usize = 8;
/// Terrain sample rays (evenly spaced headings).
pub const TERRAIN_RAYS: usize = 8;
/// Encoded floats per contact: position(2) + velocity(2) + radius(1) + kind one-hot(7)
/// + level(1) + friend(1) + submerged(1) + airborne(1) + health(1).
pub const CONTACT_DIM: usize = 17;
/// Fixed observation vector size.
pub const OBS_DIM: usize = 6 + TERRAIN_RAYS + 2 + MAX_CONTACTS * CONTACT_DIM;
/// Number of discrete actions.
pub const ACTION_COUNT: usize = 12;

/// Broad entity classification (one-hot encoded).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContactKind {
    Boat,
    Weapon,
    Aircraft,
    Collectible,
    Obstacle,
    Decoy,
    #[default]
    Other,
}

impl ContactKind {
    /// One-hot length.
    pub const LEN: usize = 7;

    fn one_hot(self, out: &mut Vec<f32>) {
        for i in 0..Self::LEN {
            out.push(if (self as usize) == i { 1.0 } else { 0.0 });
        }
    }
}

/// A normalized contact for the observation vector.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObsContact {
    /// Position relative to us (meters).
    pub dx: f32,
    pub dy: f32,
    /// Velocity relative to us (m/s).
    pub vx: f32,
    pub vy: f32,
    /// Entity radius (meters).
    pub radius: f32,
    pub kind: ContactKind,
    /// Entity level (0 for non-boats).
    pub level: u8,
    /// Same team as us.
    pub friend: bool,
    pub submerged: bool,
    pub airborne: bool,
    /// Health fraction 0..=1 (boats only; 1.0 for others).
    pub health: f32,
}

/// Own-boat state for the observation vector.
#[derive(Clone, Copy, Debug)]
pub struct ObsSelf {
    /// Health fraction 0..=1.
    pub health: f32,
    /// Speed (m/s).
    pub speed: f32,
    /// Maximum speed (m/s) of own boat type.
    pub max_speed: f32,
    /// Absolute heading (radians).
    pub heading: f32,
    /// Current commanded velocity target (m/s).
    pub velocity_target: f32,
    /// Currently submerged.
    pub submerged: bool,
    /// True if own boat is a submarine (can submerge).
    pub is_submarine: bool,
    /// Distance to world border (meters, >= 0).
    pub border_distance: f32,
    /// World radius (meters).
    pub world_radius: f32,
}

/// Encodes the full observation. `terrain` is the distance to land in hull radii along each
/// ray (large values mean open water; callers cap the values).
pub fn encode(self_state: &ObsSelf, contacts: &[ObsContact], terrain: &[f32; TERRAIN_RAYS]) -> Vec<f32> {
    let mut obs = Vec::with_capacity(OBS_DIM);

    // --- own state ---
    obs.push(self_state.health);
    obs.push((self_state.speed / self_state.max_speed.max(1.0)).clamp(0.0, 2.0));
    obs.push(self_state.heading.sin());
    obs.push(self_state.heading.cos());
    obs.push((self_state.velocity_target / self_state.max_speed.max(1.0)).clamp(0.0, 1.0));
    obs.push(if self_state.submerged { 1.0 } else { 0.0 });

    // --- terrain rays (capped by caller; 1/(1+d) style compression) ---
    for t in terrain.iter() {
        obs.push(1.0 / (1.0 + t.max(0.0)));
    }

    // --- world border ---
    obs.push((self_state.border_distance / self_state.world_radius.max(1.0)).clamp(0.0, 1.0));
    obs.push(if self_state.is_submarine { 1.0 } else { 0.0 });

    // --- contacts (nearest first; zero-padded) ---
    for i in 0..MAX_CONTACTS {
        if let Some(c) = contacts.get(i) {
            // Scale distances to roughly unit range.
            obs.push((c.dx / 1000.0).clamp(-4.0, 4.0));
            obs.push((c.dy / 1000.0).clamp(-4.0, 4.0));
            obs.push((c.vx / 10.0).clamp(-4.0, 4.0));
            obs.push((c.vy / 10.0).clamp(-4.0, 4.0));
            obs.push((c.radius / 50.0).clamp(0.0, 1.0));
            c.kind.one_hot(&mut obs);
            obs.push(c.level as f32 / 12.0);
            obs.push(if c.friend { 1.0 } else { 0.0 });
            obs.push(if c.submerged { 1.0 } else { 0.0 });
            obs.push(if c.airborne { 1.0 } else { 0.0 });
            obs.push(c.health);
        } else {
            // Padded slot: far-away "nothing" contact.
            for _ in 0..CONTACT_DIM {
                obs.push(0.0);
            }
        }
    }

    debug_assert_eq!(obs.len(), OBS_DIM);
    obs
}

/// Discrete control actions the policy can choose between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    HoldCourse = 0,
    SteerPort20 = 1,
    SteerStarboard20 = 2,
    SteerPort60 = 3,
    SteerStarboard60 = 4,
    Slow = 5,
    Cruise = 6,
    Flank = 7,
    Submerge = 8,
    Surface = 9,
    Fire = 10,
    HoldFire = 11,
}

impl Action {
    pub const ALL: [Action; ACTION_COUNT] = [
        Action::HoldCourse,
        Action::SteerPort20,
        Action::SteerStarboard20,
        Action::SteerPort60,
        Action::SteerStarboard60,
        Action::Slow,
        Action::Cruise,
        Action::Flank,
        Action::Submerge,
        Action::Surface,
        Action::Fire,
        Action::HoldFire,
    ];

    /// Heading change (radians) this action requests.
    pub fn heading_delta(self) -> f32 {
        match self {
            Action::SteerPort20 => std::f32::consts::PI / 9.0,
            Action::SteerPort60 => std::f32::consts::PI / 3.0,
            Action::SteerStarboard20 => -std::f32::consts::PI / 9.0,
            Action::SteerStarboard60 => -std::f32::consts::PI / 3.0,
            _ => 0.0,
        }
    }

    /// Velocity target as a fraction of max speed.
    pub fn velocity_fraction(self) -> Option<f32> {
        match self {
            Action::Slow => Some(0.25),
            Action::Cruise => Some(0.7),
            Action::Flank => Some(1.0),
            _ => None,
        }
    }

    pub fn wants_submerge(self) -> Option<bool> {
        match self {
            Action::Submerge => Some(true),
            Action::Surface => Some(false),
            _ => None,
        }
    }

    pub fn wants_fire(self) -> Option<bool> {
        match self {
            Action::Fire => Some(true),
            Action::HoldFire => Some(false),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obs_dim_matches() {
        let self_state = ObsSelf {
            health: 1.0,
            speed: 5.0,
            max_speed: 10.0,
            heading: 0.5,
            velocity_target: 5.0,
            submerged: false,
            is_submarine: false,
            border_distance: 1000.0,
            world_radius: 2000.0,
        };
        let obs = encode(&self_state, &[], &[100.0; TERRAIN_RAYS]);
        assert_eq!(obs.len(), OBS_DIM);
        assert_eq!(6 + TERRAIN_RAYS + 2 + MAX_CONTACTS * CONTACT_DIM, OBS_DIM);
    }

    #[test]
    fn contact_encoding_width() {
        let self_state = ObsSelf {
            health: 1.0,
            speed: 0.0,
            max_speed: 10.0,
            heading: 0.0,
            velocity_target: 0.0,
            submerged: false,
            is_submarine: false,
            border_distance: 0.0,
            world_radius: 1.0,
        };
        let empty = encode(&self_state, &[], &[100.0; TERRAIN_RAYS]).len();
        let one = encode(
            &self_state,
            &[ObsContact {
                dx: 100.0,
                dy: 0.0,
                vx: 0.0,
                vy: 0.0,
                radius: 10.0,
                kind: ContactKind::Boat,
                level: 3,
                friend: false,
                submerged: false,
                airborne: false,
                health: 1.0,
            }],
            &[100.0; TERRAIN_RAYS],
        )
        .len();
        assert_eq!(empty, one);
    }
}
