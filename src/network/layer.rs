use rand::RngExt;

use crate::network::activation::Activation;

#[derive(Debug, Clone)]
pub struct Layer {
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
    activation: Activation,
}

impl Layer {
    pub fn new(inputs: usize, outputs: usize, activation: Activation) -> Self {
        let mut rng = rand::rng();

        let mut weights = Vec::with_capacity(inputs * outputs);
        let mut biases = Vec::with_capacity(outputs);

        weights.resize_with(inputs * outputs, || rng.random_range(-1.0..1.0));
        biases.resize(outputs, 0.0);

        Self {
            inputs,
            outputs,
            weights,
            biases,
            activation,
        }
    }

    pub fn forward(&self, xs: &[f32]) -> Vec<f32> {
        assert!(xs.len() == self.inputs);

        let mut out = Vec::with_capacity(self.outputs);

        for j in 0..self.outputs {
            let mut z = self.biases[j];

            for i in 0..self.inputs {
                let w = self.weights[i * self.outputs + j];

                z += w * xs[i];
            }

            let y = self.activation.apply(z);
            out.push(y);
        }

        out
    }
}
