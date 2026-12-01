use super::common::*;
use neuralnet::training::evolution::{config::EvolutionConfig, EvolutionTrainer};

#[test]
#[ignore = "slow convergence benchmark - run manually with --ignored"]
fn xor_converges_to_mse_001() {
    let network = xor_network();
    let config = thorough_config(Some(42));
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, xor_fitness);

    let mse = -xor_fitness(&result);
    assert!(mse <= 0.01, "XOR MSE = {mse}, expected ≤ 0.01");
    assert_params_finite(&result);
}

#[test]
#[ignore = "slow convergence benchmark - run manually with --ignored"]
fn linear_regression_converges_to_mse_0001() {
    let network = regression_network();
    let config = thorough_config(Some(42));
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, linear_regression_fitness);

    let mse = -linear_regression_fitness(&result);
    assert!(
        mse <= 0.001,
        "Linear regression MSE = {mse}, expected ≤ 0.001"
    );
    assert_params_finite(&result);
}

#[test]
#[ignore = "slow convergence benchmark - run manually with --ignored"]
fn multi_output_regression_converges_to_mse_0001() {
    let network = multi_output_network();
    let config = thorough_config(Some(42));
    let trainer = EvolutionTrainer::new(config);
    let result = trainer.train(&network, multi_output_regression_fitness);

    let mse = -multi_output_regression_fitness(&result);
    assert!(mse <= 0.001, "Multi-output MSE = {mse}, expected ≤ 0.001");
    assert_params_finite(&result);
}

#[test]
#[ignore = "stochastic benchmark - observe fitness evolution across generations"]
fn fitness_improves_over_generations() {
    let network = xor_network();
    let config = EvolutionConfig {
        population_size: 50,
        generations: 100,
        mutation_strength: 0.3,
        elite_count: 5,
        seed: Some(1),
    };
    let trainer = EvolutionTrainer::new(config);

    let initial_fitness = xor_fitness(&network);
    let result = trainer.train(&network, xor_fitness);
    let final_fitness = xor_fitness(&result);

    // With elitism, fitness should not regress (final >= initial since we maximize)
    assert!(
        final_fitness >= initial_fitness,
        "Fitness regressed: {initial_fitness} -> {final_fitness}"
    );
}
