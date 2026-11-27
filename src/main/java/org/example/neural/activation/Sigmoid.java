package org.example.neural.activation;

public final class Sigmoid implements ActivationFunction {
    @Override
    public double apply(double input) {
        if (input >= 0.0) {
            return 1.0 / (1.0 + Math.exp(-input));
        }
        double exponential = Math.exp(input);
        return exponential / (1.0 + exponential);
    }

    @Override
    public double derivative(double input) {
        double output = apply(input);
        return output * (1.0 - output);
    }
}
