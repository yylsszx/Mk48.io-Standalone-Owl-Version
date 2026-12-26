// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dependency-light reinforcement learning toolkit for mk48 ship control.
//!
//! - [`Mlp`] — small tanh policy network, forward pass + softmax sampling.
//! - [`obs`] — the shared observation/action encoding (server bots, client pilot, trainer).
//! - [`Agent`] — one independently-learning policy: pre-trained weights, reward tracking and
//!   lightweight in-browser self-improvement (hill climbing on episode reward).

pub mod agent;
pub mod net;
pub mod obs;
pub mod rng;

pub use agent::Agent;
pub use net::Mlp;
