use super::common::*;
use neuralnet::network::{activation::Activation, builder::NetworkBuilder};

#[test]
fn negative_inputs_with_relu() {
    let network = NetworkBuilder::<3>::default()
        .layer::<4>(Activation::ReLU)
        .layer::<1>(Activation::Linear)
        .build();
    let input = NEGATIVE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn large_magnitude_inputs() {
    let network = NetworkBuilder::<2>::default()
        .layer::<4>(Activation::Tanh)
        .layer::<1>(Activation::Linear)
        .build();
    let input = LARGE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
    assert!(output[0].is_finite());
}

#[test]
fn sigmoid_output_finite() {
    let network = NetworkBuilder::<2>::default()
        .layer::<1>(Activation::Sigmoid)
        .build();
    let input = EXTREME_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}
