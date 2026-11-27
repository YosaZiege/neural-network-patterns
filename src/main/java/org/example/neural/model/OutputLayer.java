package org.example.neural.model;

import org.example.neural.activation.ActivationFunction;

public final class OutputLayer extends Layer {
    public OutputLayer(int size, ActivationFunction activationFunction) {
        super(size, activationFunction);
    }
}
