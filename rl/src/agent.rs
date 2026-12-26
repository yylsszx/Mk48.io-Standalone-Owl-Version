// SPDX-License-Identifier: AGPL-3.0-or-later

//! An independently-learning ship policy.

use crate::net::Mlp;
use crate::obs::{ACTION_COUNT, OBS_DIM};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};

/// One bot's brain: its own network copy plus learning bookkeeping.
///
/// Every enemy ship gets its own `Agent`, initialized from the pre-trained population
/// checkpoint (with a small per-agent perturbation, so ships stay diverse and keep exploring
/// independently while playing).
pub struct Agent {
    pub policy: Mlp,
    rng: Rng,
    /// Cumulative reward this agent earned since spawn.
    episode_reward: f32,
    /// Reward accumulated since the last decision (step shaping signal).
    step_reward: f32,
    /// Online self-improvement enabled (per-ship learning in the browser).
    learning: bool,
    /// Best reward seen by this agent's lineage (for keep-the-best hill climbing).
    best_reward: f32,
    /// Weight snapshot of the lineage best (for hill climbing).
    best_weights: Mlp,
    /// Decisions taken this episode.
    decisions: u32,
}

/// Learning knobs.
pub struct LearnConfig {
    /// Whether to sample (true) or act greedily (false).
    pub explore: bool,
    /// Exploration temperature multiplier on softmax logits (lower = greedier).
    pub temperature: f32,
    /// How much a winning episode pulls the weights along their recent direction.
    pub reinforce_step: f32,
    /// Mutation magnitude when an episode ends below the lineage best.
    pub mutate_sigma: f32,
}

impl Default for LearnConfig {
    fn default() -> Self {
        Self {
            explore: true,
            temperature: 1.0,
            reinforce_step: 0.35,
            mutate_sigma: 0.05,
        }
    }
}

impl Agent {
    /// Creates an agent from an initial policy.
    pub fn new(policy: Mlp, seed: u64) -> Self {
        let best_weights = policy.clone();
        Self {
            policy,
            rng: Rng::new(seed),
            episode_reward: 0.0,
            step_reward: 0.0,
            learning: true,
            best_reward: f32::MIN,
            best_weights,
            decisions: 0,
        }
    }

    /// Randomly initialized agent (used when no checkpoint is available yet).
    pub fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let policy = Mlp::new(Mlp::policy_dims(OBS_DIM, ACTION_COUNT), &mut rng);
        Self::new(policy, seed)
    }

    /// Chooses an action for the observation, returning (action index, action probabilities).
    pub fn act(&mut self, observation: &[f32], config: &LearnConfig) -> (usize, Vec<f32>) {
        debug_assert_eq!(observation.len(), OBS_DIM);
        self.decisions += 1;
        if config.explore && config.temperature > 0.0 {
            let layers = self.policy.forward(observation);
            let logits = Mlp::logits(&layers).to_vec();
            let scaled: Vec<f32> = logits.iter().map(|l| l / config.temperature).collect();
            let probs = Mlp::softmax(&scaled);
            let index = self.rng.choose_weighted(&probs).unwrap_or(0);
            (index, probs)
        } else {
            let index = self.policy.argmax(observation);
            (index, Vec::new())
        }
    }

    /// Records a shaping reward.
    pub fn reward(&mut self, delta: f32) {
        self.episode_reward += delta;
        self.step_reward += delta;
    }

    /// Take (and reset) the reward accumulated since the last decision.
    pub fn take_step_reward(&mut self) -> f32 {
        std::mem::take(&mut self.step_reward)
    }

    pub fn episode_reward(&self) -> f32 {
        self.episode_reward
    }

    pub fn decisions(&self) -> u32 {
        self.decisions
    }

    pub fn set_learning(&mut self, learning: bool) {
        self.learning = learning;
    }

    pub fn learning(&self) -> bool {
        self.learning
    }

    /// Ends the episode for this agent: hill-climbs its own weights based on the outcome.
    ///
    /// This is the "self-reinforcement" each ship performs independently while you play:
    /// good episodes reinforce the winning weights, bad ones fall back to the lineage best
    /// and explore around it.
    pub fn end_episode(&mut self, config: &LearnConfig) {
        if !self.learning {
            return;
        }

        if self.episode_reward > self.best_reward {
            // New lineage best: remember these weights.
            self.best_reward = self.episode_reward;
            self.best_weights = self.policy.clone();
            // Gently reinforce: nudge the weights along the direction that just won.
            let mut rng = Rng::new(self.rng.next_u64());
            let mut encouragement = self.policy.clone();
            encouragement.mutate(&mut rng, config.mutate_sigma * 0.25);
            self.policy.blend(&encouragement, config.reinforce_step * 0.25);
        } else {
            // Below the lineage best: relax back towards it, then explore around it.
            self.policy.blend(&self.best_weights, 0.5);
            let mut rng = Rng::new(self.rng.next_u64());
            self.policy.mutate(&mut rng, config.mutate_sigma);
        }

        self.episode_reward = 0.0;
        self.step_reward = 0.0;
        self.decisions = 0;
    }

    /// Best episode reward this agent's lineage has seen.
    pub fn best_reward(&self) -> f32 {
        self.best_reward
    }
}

/// Serialized agent checkpoint (population format).
#[derive(Serialize, Deserialize)]
pub struct Checkpoint {
    /// Population of serialized [`Mlp`]s (best first).
    pub population: Vec<Vec<u8>>,
    /// Obs dim the checkpoint was trained for.
    pub obs_dim: usize,
    /// Action count.
    pub action_count: usize,
    /// Training metadata.
    pub generation: u64,
    pub note: String,
}

impl Checkpoint {
    /// Deserializes an [`Mlp`] population checkpoint.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        bincode::deserialize(bytes).ok()
    }

    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        bincode::serialize(self).ok()
    }

    /// Loads the i-th policy of the checkpoint as an Mlp.
    pub fn policy(&self, index: usize) -> Option<Mlp> {
        self.population
            .get(index)
            .and_then(|bytes| Mlp::from_bytes(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_acts_in_range() {
        let mut agent = Agent::random(11);
        let config = LearnConfig::default();
        for _ in 0..10 {
            let (action, _) = agent.act(&[0.0; OBS_DIM], &config);
            assert!(action < ACTION_COUNT);
        }
    }

    #[test]
    fn checkpoint_round_trip() {
        let mut rng = Rng::new(2);
        let policy = Mlp::new(Mlp::policy_dims(OBS_DIM, ACTION_COUNT), &mut rng);
        let checkpoint = Checkpoint {
            population: vec![policy.to_bytes().unwrap()],
            obs_dim: OBS_DIM,
            action_count: ACTION_COUNT,
            generation: 1,
            note: String::from("test"),
        };
        let bytes = checkpoint.to_bytes().unwrap();
        let loaded = Checkpoint::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.generation, 1);
        assert!(loaded.policy(0).is_some());
    }
}
