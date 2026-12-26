// SPDX-License-Identifier: AGPL-3.0-or-later

//! Headless self-play trainer for the mk48 neural ship policies.
//!
//! Runs episodes of the full game simulation (no rendering, no networking) in worker threads.
//! Each enemy ship runs its own network instance initialized from the evolving population;
//! fitness is the accumulated in-game reward (damage dealt, kills, score, survival). The
//! population evolves by keep-the-top / mutate-the-rest evolution strategies.
//!
//! Also evaluates the best policy as the *player's* ship against a sea of classic heuristic
//! bots, which is the number the shipped game actually cares about.

use core_protocol::id::PlayerId;
use core_protocol::rpc::Request;
use game_server::game_service::BotAction;
use rl::agent::Checkpoint;
use rl::net::Mlp;
use rl::obs::{ACTION_COUNT, OBS_DIM};
use rl::rng::Rng;
use server::bot_nn;
use standalone::{Standalone, TICK_SECS};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let minutes: f32 = arg(&args, "--minutes", 20.0);
    let population_size: usize = arg(&args, "--population", 20);
    let episodes_per_generation: usize = arg(&args, "--episodes", 24);
    let bots_per_episode: usize = arg(&args, "--bots", 24);
    let episode_ticks: u32 = arg(&args, "--episode-ticks", 1200);
    let threads: usize = arg(&args, "--threads", 4).max(1);
    let out_path: PathBuf = PathBuf::from(arg_str(&args, "--out", "best.bincode"));

    let start = Instant::now();
    let budget = Duration::from_secs_f32(minutes * 60.0);

    // Load the existing checkpoint as the starting population, if compatible.
    let mut population: Vec<Mlp> = if let Ok(bytes) = std::fs::read("rl/checkpoints/best.bincode") {
        Checkpoint::from_bytes(&bytes)
            .filter(|c| c.obs_dim == OBS_DIM && c.action_count == ACTION_COUNT)
            .map(|c| c.population.iter().filter_map(|b| Mlp::from_bytes(b)).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    while population.len() < population_size {
        let mut rng = Rng::new(0xBEEF + population.len() as u64);
        population.push(Mlp::new(Mlp::policy_dims(OBS_DIM, ACTION_COUNT), &mut rng));
    }
    population.truncate(population_size);
    println!(
        "trainer: population={} episodes/gen={} bots={} episode_ticks={} threads={}",
        population_size, episodes_per_generation, bots_per_episode, episode_ticks, threads
    );

    let mut generation: u64 = 0;
    let mut rng = Rng::new(0xC0FFEE);
    let mut best_ever = f32::MIN;
    let mut history: Vec<(u64, f32, f32)> = Vec::new();

    while start.elapsed() < budget {
        generation += 1;
        let sigma = (0.08_f32 * 0.97_f32.powi(generation as i32)).max(0.02);

        // Publish the population for this generation.
        bot_nn::set_active_checkpoint(Some(Checkpoint {
            population: population.iter().map(|p| p.to_bytes().unwrap()).collect(),
            obs_dim: OBS_DIM,
            action_count: ACTION_COUNT,
            generation,
            note: String::new(),
        }));
        bot_nn::set_bot_mode(0);
        let _ = bot_nn::take_reward_sink(); // clear the ledger

        let sim_start = Instant::now();
        run_episodes(episodes_per_generation, bots_per_episode, episode_ticks, threads);
        let sim_elapsed = sim_start.elapsed().as_secs_f32();

        // Aggregate fitness per policy (bot id -> policy index mapping matches init_agent).
        let sink = bot_nn::take_reward_sink();
        let mut fitness = vec![0.0f32; population_size];
        let mut samples = vec![0usize; population_size];
        for (bot_id, reward) in sink.iter() {
            let index = bot_id.saturating_sub(2) as usize % population_size;
            fitness[index] += *reward;
            samples[index] += 1;
        }
        for i in 0..population_size {
            if samples[i] > 0 {
                fitness[i] /= samples[i] as f32;
            }
        }

        // Rank (best first) and report.
        let mut order: Vec<usize> = (0..population_size).collect();
        order.sort_by(|a, b| fitness[*b].partial_cmp(&fitness[*a]).unwrap());
        let best = fitness[order[0]];
        let mean: f32 = fitness.iter().sum::<f32>() / population_size as f32;
        best_ever = best_ever.max(best);
        history.push((generation, best, mean));
        println!(
            "gen {:4} | best {:8.2} | mean {:8.2} | sigma {:.3} | {:.0} sim-seconds/sec | elapsed {:.0}s",
            generation,
            best,
            mean,
            sigma,
            episode_ticks as f32 * episodes_per_generation as f32 / sim_elapsed.max(0.001),
            start.elapsed().as_secs()
        );

        // Evolve: keep the top quarter (in rank order, best first), refill with mutated
        // survivors and blends.
        let keep = (population_size / 4).max(2);
        let mut next: Vec<Mlp> = Vec::with_capacity(population_size);
        for &i in order.iter().take(keep) {
            next.push(population[i].clone());
        }
        while next.len() < population_size {
            let a = order[rng.next_u64() as usize % keep];
            let mut child = if generation % 2 == 0 && rng.next_f32() < 0.5 {
                let b = order[rng.next_u64() as usize % keep];
                let mut blended = population[a].clone();
                blended.blend(&population[b], 0.5);
                blended
            } else {
                population[a].clone()
            };
            child.mutate(&mut rng, sigma);
            next.push(child);
        }
        population = next;

        // Save a checkpoint periodically and when close to the time budget.
        if generation % 5 == 0 || start.elapsed() + Duration::from_secs(120) > budget {
            save_checkpoint(&population, generation, &out_path);
            save_report(&history, &out_path);
        }
    }

    // Final baseline evaluation: best policy drives the player's ship vs heuristic bots.
    let eval = evaluate_best_vs_heuristic(&population[0], bots_per_episode, episode_ticks);
    println!("eval: best NN pilot vs heuristic bots, mean score over 4 episodes: {}", eval);

    save_checkpoint(&population, generation, &out_path);
    save_report(&history, &out_path);
    println!(
        "trainer: finished {} generations in {:.0}s (best-ever fitness {:.1}); checkpoint at {}",
        generation,
        start.elapsed().as_secs(),
        best_ever,
        out_path.display()
    );
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn arg_str(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

/// Runs `episodes` episodes split across `threads` worker threads, rotating through all war
/// phases so policies learn to fight at every tier of the war.
fn run_episodes(episodes: usize, bots: usize, episode_ticks: u32, threads: usize) {
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|worker| {
                scope.spawn(move || {
                    let mut episode = worker;
                    while episode < episodes {
                        let mut sim = Standalone::new(bots);
                        sim.set_war_mode(standalone::WarMode::Fixed((episode % 4) as u8));
                        for _ in 0..episode_ticks {
                            sim.advance(TICK_SECS, 1);
                            sim.discard_updates();
                        }
                        episode += threads;
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("episode thread panicked");
        }
    });
}

/// Saves the population (best first).
fn save_report(history: &[(u64, f32, f32)], path: &PathBuf) {
    let report = serde_json::json!({
        "generations": history.iter().map(|(g, _, _)| g).collect::<Vec<_>>(),
        "best": history.iter().map(|(_, b, _)| b).collect::<Vec<_>>(),
        "mean": history.iter().map(|(_, _, m)| m).collect::<Vec<_>>(),
    });
    let _ = std::fs::write(
        path.with_file_name("report.json"),
        serde_json::to_string_pretty(&report).unwrap_or_default(),
    );
}

fn save_checkpoint(population: &[Mlp], generation: u64, path: &PathBuf) {
    let checkpoint = Checkpoint {
        population: population.iter().map(|p| p.to_bytes().unwrap()).collect(),
        obs_dim: OBS_DIM,
        action_count: ACTION_COUNT,
        generation,
        note: format!("trainer generation {}", generation),
    };
    if let Some(bytes) = checkpoint.to_bytes() {
        if let Err(e) = std::fs::write(path, &bytes) {
            println!("trainer: failed to write checkpoint: {}", e);
        }
    }
}

/// Evaluates the best policy driving the local player's ship against heuristic bots.
fn evaluate_best_vs_heuristic(best: &Mlp, bots: usize, ticks: u32) -> u32 {
    // Only the best policy in the active checkpoint, so the player pilot uses it.
    bot_nn::set_active_checkpoint(Some(Checkpoint {
        population: vec![best.to_bytes().unwrap()],
        obs_dim: OBS_DIM,
        action_count: ACTION_COUNT,
        generation: 0,
        note: String::from("eval"),
    }));
    bot_nn::set_bot_mode(1); // classic heuristic enemies
    bot_nn::set_war_phase(3); // the full battleship armada

    let local_id = PlayerId::SOLO_OFFLINE;
    let mut scores = Vec::new();
    for _ in 0..4 {
        let mut sim = Standalone::new(bots);
        let mut pilot = bot_nn::NnBrain::default();
        for _ in 0..ticks {
            // The pilot consumes the local player's complete view and issues commands.
            let command = {
                let complete = sim.service().world.get_player_complete(sim.local_player());
                match pilot.update(complete, local_id) {
                    BotAction::Some(command) => Some(command),
                    _ => None,
                }
            };
            if let Some(command) = command {
                sim.request(Request::Game(command));
            }
            sim.advance(TICK_SECS, 1);
            sim.discard_updates();
        }
        scores.push(sim.local_player().borrow_player().score);
    }
    bot_nn::set_active_checkpoint(None);
    scores.iter().sum::<u32>() / scores.len().max(1) as u32
}
