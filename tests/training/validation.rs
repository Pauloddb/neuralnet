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
