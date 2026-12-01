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
        assert!(config.mutation_strength >= 0.0);

        Self { config }
    }

    fn mutate_population<const INPUTS: usize, const OUTPUTS: usize>(
        &self,
        parents: &[Network<INPUTS, OUTPUTS>],
    ) -> Vec<Network<INPUTS, OUTPUTS>> {
        (0..self.config.population_size)
            .into_par_iter()
            .map_init(
                || match self.config.seed {
                    Some(seed) => StdRng::seed_from_u64(seed),
                    None => StdRng::from_rng(&mut rand::rng()),
                },
                |rng, i| {
                    if i < parents.len() {
                        return parents[i].clone();
                    }

                    let mut cloned_net = parents[i % parents.len()].clone();

                    let max_delta = self.config.mutation_strength;
                    for param in cloned_net.params_mut() {
                        *param += rng.random_range(-max_delta..max_delta);
                    }

                    cloned_net
                },
            )
            .collect::<Vec<_>>()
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

        for _ in 0..self.config.generations {
            population = self.mutate_population(&parents);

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
            .max_by(|(_, fit1), (_, fit2)| fit2.total_cmp(fit1))
            .unwrap()
            .0
    }
}
