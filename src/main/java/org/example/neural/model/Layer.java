package org.example.neural.model;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import org.example.neural.activation.ActivationFunction;

public abstract class Layer {
    private final List<Neuron> neurons;

    protected Layer(int size, ActivationFunction activationFunction) {
        if (size <= 0) {
            throw new IllegalArgumentException("A layer must contain at least one neuron");
        }
        Objects.requireNonNull(activationFunction, "activationFunction");
        List<Neuron> created = new ArrayList<>();
        for (int index = 0; index < size; index++) {
            created.add(new Neuron(activationFunction, 0));
        }
        neurons = List.copyOf(created);
    }

    protected Layer(List<Neuron> neurons) {
        if (neurons.isEmpty()) {
            throw new IllegalArgumentException("A layer must contain at least one neuron");
        }
        this.neurons = List.copyOf(neurons);
    }

    public List<Neuron> getNeurons() {
        return neurons;
    }

    public double[] forward() {
        double[] output = new double[neurons.size()];
        for (int index = 0; index < neurons.size(); index++) {
            output[index] = neurons.get(index).compute();
        }
        return output;
    }
}
