use super::common::*;
use neuralnet::training::evolution::EvolutionTrainer;

#[test]
fn same_seed_produces_identical_networks() {
    let network = xor_network();
    let config = fast_config(Some(42));
    assert_deterministic_with_seed(config, &network, xor_fitness);
}

#[test]
fn different_seeds_produce_different_networks() {
    let network = xor_network();
    let config1 = fast_config(Some(42));
    let config2 = fast_config(Some(43));

    let trainer1 = EvolutionTrainer::new(config1);
    let trainer2 = EvolutionTrainer::new(config2);

    let result1 = trainer1.train(&network, xor_fitness);
    let result2 = trainer2.train(&network, xor_fitness);

    // At least one parameter should differ
    let params_differ = result1
        .params()
        .zip(result2.params())
        .any(|(a, b)| *a != *b);
    assert!(params_differ, "Different seeds produced identical networks");
}

#[test]
fn no_seed_training_completes_without_panic() {
    let network = xor_network();
    let config = fast_config(None);
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, xor_fitness);
    assert_valid_network(&result);
}

#[test]
fn no_seed_produces_finite_parameters() {
    let network = regression_network();
    let config = fast_config(None);
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, linear_regression_fitness);
    assert_valid_network(&result);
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
