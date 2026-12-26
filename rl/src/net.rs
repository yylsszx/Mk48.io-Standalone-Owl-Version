// SPDX-License-Identifier: AGPL-3.0-or-later

//! A minimal feed-forward policy network (perceptron): input -> tanh hidden -> tanh hidden ->
//! linear output, plus softmax sampling. Small enough to run thousands of times per second in
//! wasm, simple enough to hill-climb online in the browser.

use crate::rng::Rng;
use serde::{Deserialize, Serialize};

/// A fully-connected multi-layer perceptron with tanh activations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mlp {
    /// Dimensions: [input, hidden1, hidden2, ..., output].
    dims: Vec<usize>,
    /// Flattanned weights, one row-major matrix per layer.
    weights: Vec<f32>,
    /// Biases, one vector per layer.
    biases: Vec<f32>,
}

impl Mlp {
    /// Architecture used by mk48 ship policies.
    pub fn policy_dims(input: usize, actions: usize) -> Vec<usize> {
        vec![input, 64, 64, actions]
    }

    /// Creates an MLP with the given layer dimensions, initialized with Xavier-style scaling.
    pub fn new(dims: Vec<usize>, rng: &mut Rng) -> Self {
        debug_assert!(dims.len() >= 2, "need at least input and output layers");
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for pair in dims.windows(2) {
            let (input, output) = (pair[0], pair[1]);
            let scale = (2.0 / (input + output) as f32).sqrt();
            for _ in 0..input * output {
                weights.push(rng.next_gaussian() * scale);
            }
            for _ in 0..output {
                biases.push(0.0);
            }
        }
        Self {
            dims,
            weights,
            biases,
        }
    }

    /// Number of trainable parameters.
    pub fn parameter_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }

    /// Forward pass: computes activations of every layer (for later gradient use or argmax).
    pub fn forward(&self, input: &[f32]) -> Vec<Vec<f32>> {
        debug_assert_eq!(input.len(), self.dims[0]);
        let mut layers: Vec<Vec<f32>> = vec![input.to_vec()];
        let mut weight_offset = 0usize;
        let mut bias_offset = 0usize;
        for (li, pair) in self.dims.windows(2).enumerate() {
            let (fan_in, fan_out) = (pair[0], pair[1]);
            let previous = &layers[li];
            let mut out = Vec::with_capacity(fan_out);
            for o in 0..fan_out {
                let mut acc = self.biases[bias_offset + o];
                let row = weight_offset + o * fan_in;
                for (i, x) in previous.iter().enumerate() {
                    acc += self.weights[row + i] * x;
                }
                // tanh on all but the final layer.
                if li + 2 < self.dims.len() {
                    out.push(acc.tanh());
                } else {
                    out.push(acc);
                }
            }
            weight_offset += fan_in * fan_out;
            bias_offset += fan_out;
            layers.push(out);
        }
        layers
    }

    /// Logits of the final layer (given a forward pass result).
    pub fn logits(layers: &[Vec<f32>]) -> &[f32] {
        layers.last().map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Numerically stable softmax over the last layer.
    pub fn softmax(logits: &[f32]) -> Vec<f32> {
        if logits.is_empty() {
            return Vec::new();
        }
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum.max(1e-12)).collect()
    }

    /// Samples an action from the policy softmax.
    pub fn sample(&self, input: &[f32], rng: &mut Rng) -> (usize, Vec<f32>) {
        let layers = self.forward(input);
        let logits = Self::logits(&layers);
        let probs = Self::softmax(logits);
        let index = rng
            .choose_weighted(&probs)
            .unwrap_or(0);
        (index, probs)
    }

    /// Greedy (argmax) action.
    pub fn argmax(&self, input: &[f32]) -> usize {
        let layers = self.forward(input);
        let logits = Self::logits(&layers);
        let mut best = 0usize;
        let mut best_value = f32::MIN;
        for (i, l) in logits.iter().enumerate() {
            if *l > best_value {
                best_value = *l;
                best = i;
            }
        }
        best
    }

    /// Adds gaussian noise to all weights (used for evolution / online self-improvement).
    pub fn mutate(&mut self, rng: &mut Rng, sigma: f32) {
        for w in self.weights.iter_mut() {
            *w += rng.next_gaussian() * sigma;
        }
    }

    /// Blends another network into this one: self = self * (1 - t) + other * t.
    pub fn blend(&mut self, other: &Mlp, t: f32) {
        for (a, b) in self.weights.iter_mut().zip(other.weights.iter()) {
            *a += (*b - *a) * t;
        }
        for (a, b) in self.biases.iter_mut().zip(other.biases.iter()) {
            *a += (*b - *a) * t;
        }
    }

    /// Serializes the network to bytes (bincode).
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        bincode::serialize(self).ok()
    }

    /// Deserializes a network from bytes (bincode).
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        bincode::deserialize(bytes).ok()
    }

    /// Serialized size in bytes.
    pub fn byte_len(&self) -> usize {
        (self.weights.len() + self.biases.len()) * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_shape() {
        let mut rng = Rng::new(1);
        let net = Mlp::new(vec![10, 8, 6], &mut rng);
        let layers = net.forward(&[0.5; 10]);
        assert_eq!(layers[0].len(), 10);
        assert_eq!(layers[1].len(), 8);
        assert_eq!(layers[2].len(), 6);
    }

    #[test]
    fn softmax_sums_to_one() {
        let p = Mlp::softmax(&[1.0, 2.0, 3.0, -1.0]);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn round_trip_serialization() {
        let mut rng = Rng::new(3);
        let net = Mlp::new(vec![5, 4, 3], &mut rng);
        let bytes = net.to_bytes().unwrap();
        let net2 = Mlp::from_bytes(&bytes).unwrap();
        assert_eq!(net.parameter_count(), net2.parameter_count());
        let a = net.forward(&[0.1; 5]);
        let b = net2.forward(&[0.1; 5]);
        assert_eq!(a, b);
    }
}
