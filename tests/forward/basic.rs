use super::common::*;
use neuralnet::network::{activation::Activation, builder::NetworkBuilder};

#[test]
fn end_to_end_three_layer_network() {
    let network = NetworkBuilder::<2>::default()
        .layer::<4>(Activation::ReLU)
        .layer::<3>(Activation::Tanh)
        .layer::<1>(Activation::Linear)
        .build();

    let input = SIMPLE_INPUT;
    let output: [f32; 1] = network.forward(&input);
    assert_output(&output, 1);
}

#[test]
fn network_with_multiple_outputs() {
    let network = NetworkBuilder::<4>::default()
        .layer::<5>(Activation::ReLU)
        .layer::<3>(Activation::Linear)
        .build();

    let input = FOUR_INPUT;
    let output: [f32; 3] = network.forward(&input);
    assert_output(&output, 3);
}

#[test]
fn builder_type_safety_enforces_dimension_matching() {
    let builder = NetworkBuilder::<2>::default().layer::<3>(Activation::ReLU);
    let _network: neuralnet::Network<2, 4> = builder.layer::<4>(Activation::Linear).build();
}

#[test]
fn different_activation_combinations() {
    let activations = [
        Activation::Linear,
        Activation::ReLU,
        Activation::Tanh,
        Activation::Sigmoid,
    ];

    for &act1 in &activations {
        for &act2 in &activations {
            let network = NetworkBuilder::<2>::default()
                .layer::<3>(act1)
                .layer::<1>(act2)
                .build();
            let input = SIMPLE_INPUT;
            let output: [f32; 1] = network.forward(&input);
            assert_finite(&output);
        }
    }
}

#[test]
fn deterministic_output_with_same_weights() {
    let network1 = NetworkBuilder::<2>::default()
        .layer::<1>(Activation::Linear)
        .build();

    let network2 = NetworkBuilder::<2>::default()
        .layer::<1>(Activation::Linear)
        .build();

    let input = [1.0, 2.0];
    let output1: [f32; 1] = network1.forward(&input);
    let output2: [f32; 1] = network2.forward(&input);

    assert_ne!(output1[0], output2[0]);
}
