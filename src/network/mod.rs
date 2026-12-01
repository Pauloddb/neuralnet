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

    pub fn params(&self) -> impl Iterator<Item = &f32> {
        self.layers.iter().flat_map(Layer::params)
    }

    pub fn params_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.layers.iter_mut().flat_map(Layer::params_mut)
    }

    pub fn params_count(&self) -> usize {
        self.layers.iter().map(Layer::params_count).sum()
    }
}

// ---- TESTS ----

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{activation::Activation, builder::NetworkBuilder};

    fn make_test_network() -> Network<2, 1> {
        NetworkBuilder::<2>::default()
            .layer::<3>(Activation::Linear)
            .layer::<1>(Activation::Linear)
            .build()
    }

    #[test]
    fn forward_propagates_through_layers() {
        let network = make_test_network();
        let input = [1.0, 2.0];
        let output = network.forward(&input);
        assert_eq!(output.len(), 1);
    }

    #[test]
    fn forward_output_has_correct_size() {
        let network = NetworkBuilder::<3>::default()
            .layer::<4>(Activation::ReLU)
            .layer::<5>(Activation::Tanh)
            .layer::<1>(Activation::Sigmoid)
            .build();
        let input = [0.5, -0.5, 1.0];
        let output: [f32; 1] = network.forward(&input);
        assert_eq!(output.len(), 1);
    }

    #[test]
    fn multi_output_network() {
        let network = NetworkBuilder::<2>::default()
            .layer::<4>(Activation::Linear)
            .layer::<3>(Activation::Linear)
            .build();
        let input = [1.0, 0.0];
        let output: [f32; 3] = network.forward(&input);
        assert_eq!(output.len(), 3);
    }

    #[test]
    fn single_input_single_output() {
        let network = NetworkBuilder::<1>::default()
            .layer::<1>(Activation::Linear)
            .build();
        let input = [2.0];
        let output: [f32; 1] = network.forward(&input);
        assert_eq!(output.len(), 1);
    }

    #[test]
    fn deep_network_forward() {
        let network = NetworkBuilder::<2>::default()
            .layer::<4>(Activation::ReLU)
            .layer::<4>(Activation::ReLU)
            .layer::<4>(Activation::ReLU)
            .layer::<1>(Activation::Linear)
            .build();
        let input = [1.0, -1.0];
        let output: [f32; 1] = network.forward(&input);
        assert_eq!(output.len(), 1);
    }
}
