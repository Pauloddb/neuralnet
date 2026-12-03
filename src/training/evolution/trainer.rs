use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

use crate::{Network, training::evolution::config::EvolutionConfig};

#[derive(Debug, Clone)]
pub struct EvolutionTrainer {
    config: EvolutionConfig,
}

impl EvolutionTrainer {
    pub fn new(config: EvolutionConfig) -> Self {
        assert!(config.elite_count > 0);
        assert!(config.population_size > config.elite_count);
        assert!(config.generations > 0);
        assert!(config.mutation_strength.is_finite());
        assert!(config.mutation_strength > 0.0);

        Self { config }
    }

    fn mutate_population<const INPUTS: usize, const OUTPUTS: usize>(
        &self,
        parents: &[Network<INPUTS, OUTPUTS>],
        generation: usize,
    ) -> Vec<Network<INPUTS, OUTPUTS>> {
        (0..self.config.population_size)
            .into_par_iter()
            .map(|i| {
                if i < parents.len() {
                    return parents[i].clone();
                }

                let mut rng = match self.config.seed {
                    Some(seed) => {
                        let offset = (generation as u64)
                            .wrapping_mul(self.config.population_size as u64)
                            .wrapping_add(i as u64);

                        StdRng::seed_from_u64(seed.wrapping_add(offset))
                    }
                    None => StdRng::from_rng(&mut rand::rng()),
                };

                let mut cloned_net = parents[i % parents.len()].clone();

                let max_delta = self.config.mutation_strength;

                for param in cloned_net.params_mut() {
                    *param += rng.random_range(-max_delta..max_delta);
                }

                cloned_net
            })
            .collect()
    }

    pub fn train<F, const INPUTS: usize, const OUTPUTS: usize>(
        &self,
        network: &Network<INPUTS, OUTPUTS>,
        fitness_fn: F,
    ) -> Network<INPUTS, OUTPUTS>
    where
        F: Fn(&Network<INPUTS, OUTPUTS>) -> f32 + Sync + Send,
    {
        let mut parents = vec![network.clone()];

        let mut population = Vec::with_capacity(self.config.population_size);
        let mut fitnesses = Vec::with_capacity(self.config.population_size);

        for i in 0..self.config.generations {
            population = self.mutate_population(&parents, i);

            fitnesses = population.par_iter().map(|net| fitness_fn(net)).collect();

            let mut elite = population.iter().zip(fitnesses.iter()).collect::<Vec<_>>();

            let elite_count = self.config.elite_count;

            elite.select_nth_unstable_by(elite_count, |a, b| b.1.total_cmp(a.1));

            elite.truncate(elite_count);

            parents = elite
                .into_iter()
                .map(|(net, _)| net.clone())
                .collect::<Vec<_>>();
        }

        population
            .into_iter()
            .zip(fitnesses)
            .max_by(|(_, fit1), (_, fit2)| fit1.total_cmp(fit2))
            .unwrap()
            .0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Network,
        network::{activation::Activation, builder::NetworkBuilder},
    };

    fn make_test_network() -> Network<2, 1> {
        NetworkBuilder::<2>::default()
            .layer::<4>(Activation::Tanh)
            .layer::<1>(Activation::Linear)
            .build()
    }

    #[test]
    #[should_panic]
    fn new_panics_on_zero_elite_count() {
        EvolutionTrainer::new(EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 0,
            seed: None,
        });
    }

    #[test]
    #[should_panic]
    fn new_panics_on_population_leq_elite() {
        EvolutionTrainer::new(EvolutionConfig {
            population_size: 5,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 5,
            seed: None,
        });
    }

    #[test]
    #[should_panic]
    fn new_panics_on_zero_generations() {
        EvolutionTrainer::new(EvolutionConfig {
            population_size: 10,
            generations: 0,
            mutation_strength: 0.1,
            elite_count: 1,
            seed: None,
        });
    }

    #[test]
    #[should_panic]
    fn new_panics_on_nan_mutation_strength() {
        EvolutionTrainer::new(EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: f32::NAN,
            elite_count: 1,
            seed: None,
        });
    }

    #[test]
    #[should_panic]
    fn new_panics_on_negative_mutation_strength() {
        EvolutionTrainer::new(EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: -0.1,
            elite_count: 1,
            seed: None,
        });
    }

    #[test]
    fn new_succeeds_with_valid_config() {
        let _trainer = EvolutionTrainer::new(EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 1,
            seed: Some(42),
        });
    }

    #[test]
    fn mutate_population_preserves_elites() {
        let config = EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 3,
            seed: Some(42),
        };
        let trainer = EvolutionTrainer::new(config);
        let network = make_test_network();
        let parents = vec![network.clone(); 3];
        let population = trainer.mutate_population(&parents, 0);

        assert_eq!(population.len(), 10);
        for i in 0..3 {
            for (p1, p2) in population[i].params().zip(parents[i].params()) {
                assert_eq!(p1, p2, "Elite {} was modified", i);
            }
        }
    }

    #[test]
    fn mutate_population_within_bounds() {
        let config = EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.5,
            elite_count: 2,
            seed: Some(42),
        };
        let trainer = EvolutionTrainer::new(config);
        let network = make_test_network();
        let parents = vec![network.clone(); 2];
        let population = trainer.mutate_population(&parents, 0);

        for individual in population.iter().skip(2) {
            for (orig, mutated) in parents[0].params().zip(individual.params()) {
                let delta = (mutated - orig).abs();
                assert!(
                    delta <= 0.5 + 1e-6,
                    "Mutation delta {} exceeds strength 0.5",
                    delta
                );
            }
        }
    }

    #[test]
    fn mutate_population_all_params_mutated() {
        let config = EvolutionConfig {
            population_size: 5,
            generations: 10,
            mutation_strength: 1.0,
            elite_count: 1,
            seed: Some(42),
        };
        let trainer = EvolutionTrainer::new(config);
        let network = make_test_network();
        let parents = vec![network.clone()];
        let population = trainer.mutate_population(&parents, 0);

        for individual in population.iter().skip(1) {
            let all_changed = individual
                .params()
                .zip(parents[0].params())
                .any(|(a, b)| *a != *b);
            assert!(all_changed, "Individual has no mutated params");
        }
    }

    #[test]
    fn mutate_population_deterministic_with_seed() {
        let config = EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 2,
            seed: Some(123),
        };
        let trainer = EvolutionTrainer::new(config);
        let network = make_test_network();
        let parents = vec![network.clone(); 2];

        let pop1 = trainer.mutate_population(&parents, 0);
        let pop2 = trainer.mutate_population(&parents, 0);

        for (ind1, ind2) in pop1.iter().zip(pop2.iter()) {
            for (p1, p2) in ind1.params().zip(ind2.params()) {
                assert_eq!(p1, p2);
            }
        }
    }

    #[test]
    fn population_size_matches_config() {
        let config = EvolutionConfig {
            population_size: 25,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 3,
            seed: Some(42),
        };
        let trainer = EvolutionTrainer::new(config);
        let network = make_test_network();
        let parents = vec![network.clone(); 3];
        let population = trainer.mutate_population(&parents, 0);

        assert_eq!(population.len(), 25);
    }

    #[test]
    fn mutation_delta_within_bounds_multiple_strengths() {
        for strength in [0.1, 0.5, 1.0] {
            let config = EvolutionConfig {
                population_size: 10,
                generations: 10,
                mutation_strength: strength,
                elite_count: 2,
                seed: Some(42),
            };
            let trainer = EvolutionTrainer::new(config);
            let network = make_test_network();
            let parents = vec![network.clone(); 2];
            let population = trainer.mutate_population(&parents, 0);

            for individual in population.iter().skip(2) {
                for (orig, mutated) in parents[0].params().zip(individual.params()) {
                    let delta = (mutated - orig).abs();
                    assert!(
                        delta <= strength + 1e-6,
                        "Mutation delta {} exceeds strength {}",
                        delta,
                        strength
                    );
                }
            }
        }
    }
}
