use crate::network::{Network, activation::Activation, layer::Layer};

#[derive(Debug)]
pub struct NetworkBuilder<const INPUTS: usize, const CURRENT: usize = INPUTS> {
    layers: Vec<Layer>,
}

impl<const INPUTS: usize> Default for NetworkBuilder<INPUTS> {
    fn default() -> Self {
        assert!(INPUTS > 0);
        Self { layers: Vec::new() }
    }
}

impl<const INPUTS: usize, const CURRENT: usize> NetworkBuilder<INPUTS, CURRENT> {
    pub fn layer<const OUTPUTS: usize>(
        self,
        activation: Activation,
    ) -> NetworkBuilder<INPUTS, OUTPUTS> {
        assert!(OUTPUTS > 0);

        let mut layers = self.layers;

        layers.push(Layer::new(CURRENT, OUTPUTS, activation));

        NetworkBuilder::<INPUTS, OUTPUTS> { layers }
    }

    pub fn build(self) -> Network<INPUTS, CURRENT> {
        assert!(!self.layers.is_empty());

        Network {
            layers: self.layers,
        }
    }
}

// ---- TESTS ----

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::activation::Activation;

    #[test]
    fn default_creates_empty_builder() {
        let builder: NetworkBuilder<3> = NetworkBuilder::default();
        assert!(builder.layers.is_empty());
    }

    #[test]
    fn layer_adds_layer_and_updates_current() {
        let builder = NetworkBuilder::<2>::default().layer::<3>(Activation::ReLU);
        assert_eq!(builder.layers.len(), 1);
    }

    #[test]
    fn layer_chains_multiple_layers() {
        let builder = NetworkBuilder::<2>::default()
            .layer::<4>(Activation::ReLU)
            .layer::<5>(Activation::Tanh)
            .layer::<1>(Activation::Linear);
        assert_eq!(builder.layers.len(), 3);
    }

    #[test]
    fn build_creates_network_with_correct_dimensions() {
        let network = NetworkBuilder::<2>::default()
            .layer::<3>(Activation::ReLU)
            .layer::<1>(Activation::Linear)
            .build();
        assert_eq!(network.layers.len(), 2);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn build_panics_on_empty_layers() {
        NetworkBuilder::<2>::default().build();
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn default_panics_on_zero_inputs() {
        let _builder: NetworkBuilder<0> = NetworkBuilder::default();
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn layer_panics_on_zero_outputs() {
        NetworkBuilder::<2>::default().layer::<0>(Activation::Linear);
    }

    #[test]
    fn builder_type_safety_prevents_mismatched_layers() {
        let builder = NetworkBuilder::<2>::default().layer::<3>(Activation::ReLU);
        let _network: Network<2, 4> = builder.layer::<4>(Activation::Linear).build();
    }
}
