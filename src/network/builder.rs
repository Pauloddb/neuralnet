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
