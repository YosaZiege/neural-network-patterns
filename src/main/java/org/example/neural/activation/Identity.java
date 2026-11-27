package org.example.neural.activation;

public final class Identity implements ActivationFunction {
    @Override
    public double apply(double input) {
        return input;
    }

    @Override
    public double derivative(double input) {
        return 1.0;
    }
}
