# Mk48.io — Standalone Owl Edition

An extensively modified fork of [Mk48.io](https://mk48.io) (© Softbear, Inc., AGPL-3.0-or-later)
rebuilt as a **fully offline single-player game** with **neural-network ship AI**.

## What makes this fork different

| | Upstream mk48.io | This fork |
|---|---|---|
| Game server | Native Rust binary + websockets | **Runs inside your browser** (compiled to wasm) |
| Enemy AI | Heuristic | **Independent, self-improving neural networks** |
| Your ship | Manual | Manual, **RL network**, **editable script**, **LLM**, or **local open-source model** |
| Network | Required | None — everything is local |

## Architecture

- `engine/standalone/` — the whole game simulation (the original server code, now
  wasm-compatible) driven by a thin local harness that speaks the exact same bincode
  protocol as the multiplayer server. The unmodified game client connects to it through an
  in-page WebSocket shim (`client/standalone/standalone-socket.js`), so protocol fidelity is
  byte-for-byte.
- `rl/` — a dependency-light MLP toolkit (policies, shared observation/action encoding,
  per-agent online hill-climbing).
- `server/src/bot_nn.rs` — every enemy ship gets its own `NnBrain`: a policy network
  initialized from the embedded pre-trained population (`rl/checkpoints/best.bincode`) with a
  per-ship perturbation, which keeps learning from its own episodes while you play.
  The classic mk48 heuristic AI remains available at runtime (`bot_nn::set_bot_mode`).
- `client/src/ai_pilot.rs` + `client/standalone/ai-bridge.js` — five pilot modes for your own
  ship: manual (default), RL network, an **editable JavaScript captain script** (gets a
  structured JSON view of the situation ~2x/s; return an intent letter or a direct
  `{steerToBearing, throttle, fire}` object), LLM (any OpenAI-compatible endpoint), and local
  model (SmolLM2-135M-Instruct via transformers.js, downloaded on demand).
- The default sea carries 64 AI ships at roughly twice the hosted-game density
  (override with `?bots=N`), and a **brutal war escalation system**: as the battle rages,
  reinforcement fleets arrive at ever-higher tiers (patrol boats → destroyers → cruisers →
  battleship armada). Sinking bigger ships pays bigger loot, so your own fleet grows with
  the war.
- Adjustable battle speed (0.5x / 1x / 2x / 3x) from the AI panel, `?speed=N`, or
  localStorage.
- The trainer rotates through all four war phases so policies learn to fight at every tier.
- `trainer/` — headless self-play trainer (population evolution, fitness from in-game
  rewards, baseline evaluation vs the classic AI). CI: `.github/workflows/train.yml`.

## Building

Standalone client + in-browser simulation (what CI builds and deploys):

```sh
rustup default nightly-2022-08-14
rustup target add wasm32-unknown-unknown
(cd engine && cargo build -p standalone --release --target wasm32-unknown-unknown)
wasm-bindgen --target web --out-dir client/standalone --out-name standalone \
  engine/target/wasm32-unknown-unknown/release/standalone.wasm
(cd client && trunk build --release)
```

Native multiplayer server (unchanged from upstream, needs `client/dist/`):

```sh
(cd server && cargo run --release)
```

Training:

```sh
(cd trainer && cargo run --release -- --minutes 25 --out ../rl/checkpoints/best.bincode)
```

## Credits

- Upstream game: [SoftbearStudios/mk48](https://github.com/SoftbearStudios/mk48) (AGPL-3.0-or-later)
- Base fork: [Owly1Kenobi/Mk48.io-Standalone-Owl-Version](https://github.com/Owly1Kenobi/Mk48.io-Standalone-Owl-Version)
- Local model: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Apache-2.0), ONNX export by onnx-community

Mk48.io is a trademark of Softbear, Inc. This fork is not affiliated with or endorsed by
Softbear, Inc.
