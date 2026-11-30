pub fn assert_finite(output: &[f32]) {
    for val in output {
        assert!(val.is_finite(), "output contains non-finite value: {val}");
    }
}

pub fn assert_output<const N: usize>(output: &[f32; N], expected_len: usize) {
    assert_eq!(output.len(), expected_len);
    assert_finite(output);
}

pub const SIMPLE_INPUT: [f32; 2] = [0.5, -0.5];
pub const SINGLE_INPUT: [f32; 1] = [5.0];
pub const WIDE_INPUT_100: [f32; 100] = [0.1; 100];
pub const TWO_INPUT: [f32; 2] = [1.0, -1.0];
pub const THREE_INPUT: [f32; 3] = [0.1, -0.2, 0.3];
pub const FOUR_INPUT: [f32; 4] = [1.0, 0.0, -1.0, 0.5];
pub const LARGE_INPUT: [f32; 2] = [1000.0, -1000.0];
pub const EXTREME_INPUT: [f32; 2] = [100.0, -100.0];
pub const NEGATIVE_INPUT: [f32; 3] = [-5.0, -3.0, -1.0];
