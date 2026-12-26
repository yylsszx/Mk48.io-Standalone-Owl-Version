// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The mk48 game world and simulation.
//!
//! Compiled natively this is the heart of the multiplayer server (see `main.rs`). Compiled to
//! `wasm32-unknown-unknown` (via the `standalone` crate) it powers the single-player build that
//! runs entirely in the player's browser.

#![feature(drain_filter)]
#![feature(new_uninit)]
#![feature(get_mut_unchecked)]
#![feature(hash_drain_filter)]
#![feature(type_alias_impl_trait)]
#![feature(generic_associated_types)]

pub mod arena;
pub mod bot;
pub mod bot_nn;
pub mod collision;
pub mod complete_ref;
pub mod contact_ref;
pub mod entities;
pub mod entity;
pub mod entity_extension;
pub mod noise;
pub mod player;
pub mod protocol;
pub mod server;
pub mod world;
pub mod world_inbound;
pub mod world_mutation;
pub mod world_outbound;
pub mod world_physics;
pub mod world_physics_radius;
pub mod world_spawn;

#[cfg(test)]
mod world_test;
