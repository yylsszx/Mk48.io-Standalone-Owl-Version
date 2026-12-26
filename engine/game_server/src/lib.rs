// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

#![feature(drain_filter)]
#![feature(new_uninit)]
#![feature(get_mut_unchecked)]
#![feature(async_closure)]
#![feature(hash_drain_filter)]
#![feature(generic_associated_types)]
#![feature(binary_heap_into_iter_sorted)]
#![feature(once_cell)]
#![feature(int_roundings)]
#![feature(is_sorted)]
#![feature(variant_count)]
#![feature(result_into_ok_or_err)]
#![feature(result_option_inspect)]

// Modules available on all targets (native + wasm32 for the standalone/single-player build).
pub mod bot;
pub mod game_service;
pub mod ordered_set;
pub mod player;
#[macro_use]
pub mod util;

#[cfg(not(target_arch = "wasm32"))]
#[path = "team.rs"]
pub mod team;
#[cfg(target_arch = "wasm32")]
#[path = "team_wasm.rs"]
pub mod team;

#[cfg(not(target_arch = "wasm32"))]
#[path = "client.rs"]
pub mod client;
#[cfg(target_arch = "wasm32")]
#[path = "client_wasm.rs"]
pub mod client;

#[cfg(not(target_arch = "wasm32"))]
#[path = "context.rs"]
pub mod context;
#[cfg(target_arch = "wasm32")]
#[path = "context_wasm.rs"]
pub mod context;

// Native-only modules (actix/tokio/db/fs-backed).
#[cfg(not(target_arch = "wasm32"))]
pub mod admin;
#[cfg(not(target_arch = "wasm32"))]
pub mod chat;
#[cfg(not(target_arch = "wasm32"))]
pub mod context_service;
#[cfg(not(target_arch = "wasm32"))]
pub mod discord;
#[cfg(not(target_arch = "wasm32"))]
pub mod entry_point;
#[cfg(not(target_arch = "wasm32"))]
pub mod infrastructure;
#[cfg(not(target_arch = "wasm32"))]
pub mod invitation;
#[cfg(not(target_arch = "wasm32"))]
pub mod leaderboard;
#[cfg(not(target_arch = "wasm32"))]
pub mod liveboard;
#[cfg(not(target_arch = "wasm32"))]
pub mod metric;
#[cfg(not(target_arch = "wasm32"))]
pub mod options;
#[cfg(not(target_arch = "wasm32"))]
pub mod status;
#[cfg(not(target_arch = "wasm32"))]
pub mod static_files;
#[cfg(not(target_arch = "wasm32"))]
pub mod system;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod log;
