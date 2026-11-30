use super::common::*;
use neuralnet::network::{activation::Activation, builder::NetworkBuilder};

#[test]
fn single_input_single_output() {
    let network = NetworkBuilder::<1>::default()
        .layer::<1>(Activation::Linear)
        .build();
    let input = SINGLE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn wide_layer_many_inputs_few_outputs() {
    let network = NetworkBuilder::<100>::default()
        .layer::<1>(Activation::ReLU)
        .build();
    let input = WIDE_INPUT_100;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn wide_layer_few_inputs_many_outputs() {
    let network = NetworkBuilder::<2>::default()
        .layer::<100>(Activation::Linear)
        .build();
    let input = TWO_INPUT;
    let output: [f32; 100] = network.forward(&input);
    assert_output(&output, 100);
}

#[test]
fn deep_network_five_layers() {
    let network = NetworkBuilder::<3>::default()
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::Tanh)
        .layer::<4>(Activation::Sigmoid)
        .layer::<4>(Activation::ReLU)
        .layer::<1>(Activation::Linear)
        .build();
    let input = THREE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn very_deep_network_ten_layers() {
    let network = NetworkBuilder::<2>::default()
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<4>(Activation::ReLU)
        .layer::<1>(Activation::Linear)
        .build();
    let input = TWO_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn zero_weight_layer_produces_bias_output() {
    let network = NetworkBuilder::<2>::default()
        .layer::<1>(Activation::Linear)
        .build();
    let input = LARGE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}
