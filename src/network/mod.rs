use crate::network::layer::Layer;

pub mod activation;
pub mod builder;
pub mod layer;

#[derive(Debug, Clone)]
pub struct Network<const INPUTS: usize, const OUTPUTS: usize> {
    layers: Vec<Layer>,
}

impl<const INPUTS: usize, const OUTPUTS: usize> Network<INPUTS, OUTPUTS> {
    pub fn forward(&self, xs: &[f32; INPUTS]) -> [f32; OUTPUTS] {
        let mut curr = xs.to_vec();

        for layer in &self.layers {
            curr = layer.forward(&curr);
        }

        curr.try_into().unwrap()
    }
}
