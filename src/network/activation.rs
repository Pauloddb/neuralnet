#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Linear,
    ReLU,
    Tanh,
    Sigmoid,
}

impl Activation {
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::Linear => x,
            Self::ReLU => x.max(0.0),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

// ---- TESTS ----

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_returns_input() {
        assert_eq!(Activation::Linear.apply(5.0), 5.0);
        assert_eq!(Activation::Linear.apply(-3.0), -3.0);
        assert_eq!(Activation::Linear.apply(0.0), 0.0);
    }

    #[test]
    fn relu_clamps_negative_to_zero() {
        assert_eq!(Activation::ReLU.apply(-1.0), 0.0);
        assert_eq!(Activation::ReLU.apply(-100.0), 0.0);
        assert_eq!(Activation::ReLU.apply(0.0), 0.0);
        assert_eq!(Activation::ReLU.apply(5.0), 5.0);
    }

    #[test]
    fn tanh_bounded_between_minus_one_and_one() {
        assert!((Activation::Tanh.apply(100.0) - 1.0).abs() < 1e-6);
        assert!((Activation::Tanh.apply(-100.0) + 1.0).abs() < 1e-6);
        assert_eq!(Activation::Tanh.apply(0.0), 0.0);
    }

    #[test]
    fn sigmoid_bounded_between_zero_and_one() {
        assert!((Activation::Sigmoid.apply(100.0) - 1.0).abs() < 1e-6);
        assert!((Activation::Sigmoid.apply(-100.0) - 0.0).abs() < 1e-6);
        assert!((Activation::Sigmoid.apply(0.0) - 0.5).abs() < 1e-6);
    }
}
