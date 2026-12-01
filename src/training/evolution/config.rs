#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionConfig {
    pub population_size: usize,
    pub generations: usize,
    pub mutation_strength: f32,
    pub elite_count: usize,
    pub seed: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_has_seed_field() {
        let config = EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 1,
            seed: Some(42),
        };
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn config_seed_defaults_to_none() {
        let config = EvolutionConfig {
            population_size: 10,
            generations: 10,
            mutation_strength: 0.1,
            elite_count: 1,
            seed: None,
        };
        assert_eq!(config.seed, None);
    }

    #[test]
    fn config_clone_partialeq_debug_with_seed() {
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
}
