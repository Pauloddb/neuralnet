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

    pub fn params(&self) -> impl Iterator<Item = &f32> {
        self.weights.iter().chain(self.biases.iter())
    }

    pub fn params_mut(&mut self) -> impl Iterator<Item = &mut f32> {
        self.weights.iter_mut().chain(self.biases.iter_mut())
    }

    pub fn params_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }
}

// ---- TESTS ----

#[cfg(test)]
mod tests {
    use super::*;

    fn layer_with_weights(
        inputs: usize,
        outputs: usize,
        weights: Vec<f32>,
        biases: Vec<f32>,
        activation: Activation,
    ) -> Layer {
        Layer {
            inputs,
            outputs,
            weights,
            biases,
            activation,
        }
    }

    #[test]
    fn forward_computes_correct_output() {
        let layer = layer_with_weights(
            2,
            3,
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0],
            Activation::Linear,
        );
        let input = [1.0, 2.0];
        let output = layer.forward(&input);
        assert_eq!(output.len(), 3);
        assert!((output[0] - 3.0).abs() < 1e-6);
        assert!((output[1] - 2.0).abs() < 1e-6);
        assert!((output[2] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn forward_with_bias() {
        let layer = layer_with_weights(2, 1, vec![1.0, 1.0], vec![5.0], Activation::Linear);
        let input = [1.0, 2.0];
        let output = layer.forward(&input);
        assert!((output[0] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn forward_applies_activation() {
        let layer = layer_with_weights(2, 1, vec![1.0, 1.0], vec![0.0], Activation::ReLU);
        let input = [-2.0, 1.0];
        let output = layer.forward(&input);
        assert_eq!(output[0], 0.0);
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn forward_panics_on_wrong_input_size() {
        let layer = layer_with_weights(2, 1, vec![1.0, 1.0], vec![0.0], Activation::Linear);
        layer.forward(&[1.0]);
    }

    #[test]
    fn single_neuron_layer() {
        let layer = layer_with_weights(3, 1, vec![0.5, -0.5, 1.0], vec![0.1], Activation::Linear);
        let input = [1.0, 2.0, 3.0];
        let output = layer.forward(&input);
        assert!((output[0] - (0.5 * 1.0 - 0.5 * 2.0 + 1.0 * 3.0 + 0.1)).abs() < 1e-6);
    }

    #[test]
    fn new_creates_layer_with_correct_dimensions() {
        let layer = Layer::new(4, 5, Activation::Tanh);
        assert_eq!(layer.inputs, 4);
        assert_eq!(layer.outputs, 5);
        assert_eq!(layer.weights.len(), 20);
        assert_eq!(layer.biases.len(), 5);
    }
}
