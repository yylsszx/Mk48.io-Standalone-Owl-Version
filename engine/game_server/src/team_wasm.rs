// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Minimal wasm32 replacement for `team.rs`. The standalone (single-player) build has no teams,
//! so only the per-player data the game logic touches is kept.

use core_protocol::id::TeamId;
use std::collections::VecDeque;

/// Data related to team, stored in player.
#[derive(Debug, Default)]
pub struct PlayerTeamData {
    status: PlayerTeamStatus,
    /// The last [`TeamId`] the game service was informed of via
    /// [`crate::game_service::GameArenaService::player_changed_team`].
    pub(crate) previous_team_id: Option<TeamId>,
}

impl PlayerTeamData {
    /// Gets [`TeamId`] if teamed, otherwise [`None`].
    pub fn team_id(&self) -> Option<TeamId> {
        match &self.status {
            PlayerTeamStatus::Teamed { team_id } => Some(*team_id),
            PlayerTeamStatus::Solo { .. } => None,
        }
    }
}

#[derive(Debug)]
pub enum PlayerTeamStatus {
    Teamed {
        /// Team player is currently a member of.
        team_id: TeamId,
    },
    Solo {
        /// Teams player is requesting to join.
        joins: VecDeque<TeamId>,
    },
}

impl Default for PlayerTeamStatus {
    fn default() -> Self {
        Self::solo()
    }
}

impl PlayerTeamStatus {
    fn solo() -> Self {
        Self::Solo {
            joins: VecDeque::default(),
        }
    }
}
