use super::common::*;
use neuralnet::training::evolution::{config::EvolutionConfig, EvolutionTrainer};

#[test]
fn config_requires_elite_count_gt_zero() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: 0.1,
        elite_count: 0,
        seed: None,
    };
    let result = std::panic::catch_unwind(|| EvolutionTrainer::new(config));
    assert!(result.is_err(), "Should panic when elite_count is 0");
}

#[test]
fn config_requires_population_gt_elite() {
    let config = EvolutionConfig {
        population_size: 5,
        generations: 10,
        mutation_strength: 0.1,
        elite_count: 5,
        seed: None,
    };
    let result = std::panic::catch_unwind(|| EvolutionTrainer::new(config));
    assert!(
        result.is_err(),
        "Should panic when population_size <= elite_count"
    );
}

#[test]
fn config_requires_generations_gt_zero() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 0,
        mutation_strength: 0.1,
        elite_count: 1,
        seed: None,
    };
    let result = std::panic::catch_unwind(|| EvolutionTrainer::new(config));
    assert!(result.is_err(), "Should panic when generations is 0");
}

#[test]
fn config_requires_finite_mutation_strength() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: f32::NAN,
        elite_count: 1,
        seed: None,
    };
    let result = std::panic::catch_unwind(|| EvolutionTrainer::new(config));
    assert!(
        result.is_err(),
        "Should panic when mutation_strength is NaN"
    );
}

#[test]
fn config_requires_non_negative_mutation_strength() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: -0.1,
        elite_count: 1,
        seed: None,
    };
    let result = std::panic::catch_unwind(|| EvolutionTrainer::new(config));
    assert!(
        result.is_err(),
        "Should panic when mutation_strength is negative"
    );
}

#[test]
fn config_accepts_valid_values_with_seed() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: 0.1,
        elite_count: 1,
        seed: Some(42),
    };
    let _trainer = EvolutionTrainer::new(config);
}

#[test]
fn config_accepts_valid_values_without_seed() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: 0.1,
        elite_count: 1,
        seed: None,
    };
    let _trainer = EvolutionTrainer::new(config);
}

#[test]
fn config_clone_partialeq_debug() {
    let config = EvolutionConfig {
        population_size: 10,
        generations: 10,
        mutation_strength: 0.1,
        elite_count: 1,
        seed: Some(42),
    };
    let _cloned = config.clone();
    assert_eq!(config, config);
    let _debug = format!("{:?}", config);
}

#[test]
fn same_seed_produces_identical_networks() {
    let network = xor_network();
    let config = fast_config(Some(42));
    assert_deterministic_with_seed(config, &network, xor_fitness);
}

#[test]
fn no_seed_training_completes_without_panic() {
    let network = xor_network();
    let config = fast_config(None);
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, xor_fitness);
    assert_params_finite(&result);
}

#[test]
fn no_seed_produces_finite_parameters() {
    let network = regression_network();
    let config = fast_config(None);
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, linear_regression_fitness);
    assert_params_finite(&result);
}

#[test]
fn determinism_across_multiple_runs() {
    let network = xor_network();
    let config = fast_config(Some(123));

    let trainer = EvolutionTrainer::new(config.clone());
    let r1 = trainer.train(&network, xor_fitness);

    let trainer = EvolutionTrainer::new(config.clone());
    let r2 = trainer.train(&network, xor_fitness);

    let trainer = EvolutionTrainer::new(config);
    let r3 = trainer.train(&network, xor_fitness);

    for (p1, p2) in r1.params().zip(r2.params()) {
        assert_eq!(p1, p2);
    }
    for (p1, p2) in r2.params().zip(r3.params()) {
        assert_eq!(p1, p2);
    }
}

#[test]
fn seed_reproducibility_with_different_problems() {
    let config = fast_config(Some(999));

    // XOR
    assert_deterministic_with_seed(config.clone(), &xor_network(), xor_fitness);
    // Linear regression
    assert_deterministic_with_seed(
        config.clone(),
        &regression_network(),
        linear_regression_fitness,
    );
    // Multi-output
    assert_deterministic_with_seed(
        config,
        &multi_output_network(),
        multi_output_regression_fitness,
    );
}
