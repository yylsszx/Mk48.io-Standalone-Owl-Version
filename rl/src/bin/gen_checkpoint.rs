// SPDX-License-Identifier: AGPL-3.0-or-later

//! Writes a fresh (untrained) policy population checkpoint to rl/checkpoints/best.bincode.
//!
//! The real checkpoint is produced by the trainer (see trainer/); this utility exists so the
//! repo always contains a loadable placeholder.

use rl::agent::Checkpoint;
use rl::net::Mlp;
use rl::obs::{ACTION_COUNT, OBS_DIM};
use rl::rng::Rng;

fn main() {
    let population_size = 12;
    let mut population = Vec::with_capacity(population_size);
    for i in 0..population_size {
        let mut rng = Rng::new(0x5EED_0000 + i as u64);
        let policy = Mlp::new(Mlp::policy_dims(OBS_DIM, ACTION_COUNT), &mut rng);
        population.push(policy.to_bytes().expect("serialize policy"));
    }

    let checkpoint = Checkpoint {
        population,
        obs_dim: OBS_DIM,
        action_count: ACTION_COUNT,
        generation: 0,
        note: String::from("placeholder: untrained random population (trainer will replace)"),
    };

    let bytes = checkpoint.to_bytes().expect("serialize checkpoint");
    std::fs::create_dir_all("checkpoints").expect("create checkpoints dir");
    std::fs::write("checkpoints/best.bincode", &bytes).expect("write checkpoint");
    println!(
        "wrote checkpoints/best.bincode ({} bytes, generation 0, {} policies)",
        bytes.len(),
        population_size
    );
}
