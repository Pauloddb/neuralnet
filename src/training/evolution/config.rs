#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionConfig {
    pub population_size: usize,
    pub generations: usize,
    pub mutation_strength: f32,
    pub elite_count: usize,
    pub seed: Option<u64>,
}
