package org.example.neural.model;

import org.example.neural.activation.ActivationFunction;

public final class HiddenLayer extends Layer {
    public HiddenLayer(int size, ActivationFunction activationFunction) {
        super(size, activationFunction);
    }
}
