package org.example.neural.model;

import org.example.neural.activation.Identity;

public final class InputLayer extends Layer {
    public InputLayer(int size) {
        super(size, new Identity());
    }

    @Override
    public double[] forward() {
        return getNeurons().stream().mapToDouble(Neuron::getOutput).toArray();
    }
}
