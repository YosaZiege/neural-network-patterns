package org.example.neural.activation;

import java.util.Objects;

public final class LegacyActivationAdapter implements ActivationFunction {
    private final LegacyActivation legacy;

    public LegacyActivationAdapter(LegacyActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy, "legacy");
    }

    @Override
    public double apply(double input) {
        return legacy.evaluate(input);
    }

    @Override
    public double derivative(double input) {
        double step = 1.0e-5 * Math.max(1.0, Math.abs(input));
        return (legacy.evaluate(input + step) - legacy.evaluate(input - step)) / (2.0 * step);
    }
}
