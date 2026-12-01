#![allow(dead_code, unused_imports)]

use neuralnet::{
    network::{activation::Activation, builder::NetworkBuilder},
    training::evolution::{config::EvolutionConfig, EvolutionTrainer},
    Network,
};

pub fn assert_finite(output: &[f32]) {
    for val in output {
        assert!(val.is_finite(), "output contains non-finite value: {val}");
    }
}

pub fn assert_output<const N: usize>(output: &[f32; N], expected_len: usize) {
    assert_eq!(output.len(), expected_len);
    assert_finite(output);
}

pub const SIMPLE_INPUT: [f32; 2] = [0.5, -0.5];
pub const SINGLE_INPUT: [f32; 1] = [5.0];
pub const WIDE_INPUT_100: [f32; 100] = [0.1; 100];
pub const TWO_INPUT: [f32; 2] = [1.0, -1.0];
pub const THREE_INPUT: [f32; 3] = [0.1, -0.2, 0.3];
pub const FOUR_INPUT: [f32; 4] = [1.0, 0.0, -1.0, 0.5];
pub const LARGE_INPUT: [f32; 2] = [1000.0, -1000.0];
pub const EXTREME_INPUT: [f32; 2] = [100.0, -100.0];
pub const NEGATIVE_INPUT: [f32; 3] = [-5.0, -3.0, -1.0];

// Fitness functions
pub fn xor_fitness(net: &Network<2, 1>) -> f32 {
    let inputs = XOR_INPUTS;
    let targets = XOR_OUTPUTS;
    let mut mse = 0.0;
    for (input, target) in inputs.iter().zip(targets.iter()) {
        let output = net.forward(input);
        mse += (output[0] - target[0]).powi(2);
    }
    -(mse / 4.0)
}

pub fn linear_regression_fitness(net: &Network<2, 1>) -> f32 {
    // y = 2x + 1
    let inputs = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    let targets = [[1.0], [3.0], [5.0], [7.0]];
    let mut mse = 0.0;
    for (input, target) in inputs.iter().zip(targets.iter()) {
        let output = net.forward(input);
        mse += (output[0] - target[0]).powi(2);
    }
    -(mse / 4.0)
}

pub fn multi_output_regression_fitness(net: &Network<3, 2>) -> f32 {
    // Multi-output: y1 = x1 + x2, y2 = x1 - x2
    let inputs = [
        [1.0, 2.0, 0.0],
        [3.0, 1.0, 0.0],
        [0.5, -0.5, 0.0],
        [-1.0, -2.0, 0.0],
    ];
    let targets = [[3.0, -1.0], [4.0, 2.0], [0.0, 1.0], [-3.0, 1.0]];
    let mut mse = 0.0;
    for (input, target) in inputs.iter().zip(targets.iter()) {
        let output = net.forward(input);
        for (o, t) in output.iter().zip(target.iter()) {
            mse += (o - t).powi(2);
        }
    }
    -(mse / (4.0 * 2.0))
}

pub const XOR_INPUTS: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];

pub const XOR_OUTPUTS: [[f32; 1]; 4] = [[0.0], [1.0], [1.0], [0.0]];

// Standard networks for tests
pub fn xor_network() -> Network<2, 1> {
    NetworkBuilder::<2>::default()
        .layer::<4>(Activation::Tanh)
        .layer::<1>(Activation::Linear)
        .build()
}

pub fn regression_network() -> Network<2, 1> {
    NetworkBuilder::<2>::default()
        .layer::<8>(Activation::Tanh)
        .layer::<1>(Activation::Linear)
        .build()
}

pub fn multi_output_network() -> Network<3, 2> {
    NetworkBuilder::<3>::default()
        .layer::<8>(Activation::Tanh)
        .layer::<2>(Activation::Linear)
        .build()
}

// Config presets
pub fn fast_config(seed: Option<u64>) -> EvolutionConfig {
    EvolutionConfig {
        population_size: 20,
        generations: 50,
        mutation_strength: 0.1,
        elite_count: 2,
        seed,
    }
}

pub fn thorough_config(seed: Option<u64>) -> EvolutionConfig {
    EvolutionConfig {
        population_size: 100,
        generations: 500,
        mutation_strength: 0.5,
        elite_count: 10,
        seed,
    }
}

// Validation helpers
pub fn assert_valid_network<const I: usize, const O: usize>(net: &Network<I, O>) {
    for param in net.params() {
        assert!(param.is_finite(), "Network contains non-finite parameter");
    }
    assert_eq!(net.params_count(), net.params().count());
}

// Determinism helper
pub fn assert_deterministic_with_seed<const I: usize, const O: usize, F>(
    config: EvolutionConfig,
    network: &Network<I, O>,
    fitness_fn: F,
) where
    F: Fn(&Network<I, O>) -> f32 + Sync + Send + Clone,
{
    let trainer = EvolutionTrainer::new(config.clone());
    let result1 = trainer.train(network, fitness_fn.clone());
    let result2 = trainer.train(network, fitness_fn);

    // Compare all parameters exactly
    for (p1, p2) in result1.params().zip(result2.params()) {
        assert_eq!(p1, p2, "Parameters differ with same seed");
    }
}

// Population & mutation helpers for deterministic tests
pub fn assert_population_size(population: &[Network<2, 1>], expected: usize) {
    assert_eq!(population.len(), expected, "Population size mismatch");
}

pub fn assert_elites_preserved(
    population: &[Network<2, 1>],
    parents: &[Network<2, 1>],
    elite_count: usize,
) {
    for i in 0..elite_count {
        for (p1, p2) in population[i].params().zip(parents[i].params()) {
            assert_eq!(p1, p2, "Elite {} was modified", i);
        }
    }
}

pub fn assert_mutation_within_bounds(
    original: &Network<2, 1>,
    mutated: &Network<2, 1>,
    strength: f32,
) {
    for (orig, mut_param) in original.params().zip(mutated.params()) {
        let delta = (mut_param - orig).abs();
        assert!(
            delta <= strength + 1e-6,
            "Mutation delta {} exceeds strength {}",
            delta,
            strength
        );
    }
}

pub fn assert_params_finite<const I: usize, const O: usize>(net: &Network<I, O>) {
    for param in net.params() {
        assert!(param.is_finite(), "Network contains non-finite parameter");
    }
}
