package org.example.neural.model;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import org.example.neural.activation.ActivationFunction;

public final class Neuron {
    private final List<Connection> incomingConnections = new ArrayList<>();
    private ActivationFunction activationFunction;
    private double bias;
    private double weightedInput;
    private double output;

    public Neuron(ActivationFunction activationFunction, double bias) {
        setActivationFunction(activationFunction);
        setBias(bias);
    }

    public double compute() {
        weightedInput = bias;
        for (Connection connection : incomingConnections) {
            weightedInput += connection.getWeight() * connection.getSource().getOutput();
        }
        setOutput(activationFunction.apply(weightedInput));
        return output;
    }

    void addIncomingConnection(Connection connection) {
        if (incomingConnections.stream().anyMatch(existing -> existing.getSource() == connection.getSource())) {
            throw new IllegalArgumentException("Duplicate connection source");
        }
        incomingConnections.add(connection);
    }

    public List<Connection> getIncomingConnections() {
        return List.copyOf(incomingConnections);
    }

    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }

    public void setActivationFunction(ActivationFunction activationFunction) {
        this.activationFunction = Objects.requireNonNull(activationFunction, "activationFunction");
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        if (!Double.isFinite(bias)) {
            throw new IllegalArgumentException("Bias must be finite");
        }
        this.bias = bias;
    }

    public double getWeightedInput() {
        return weightedInput;
    }

    public double getOutput() {
        return output;
    }

    public void setOutput(double output) {
        if (!Double.isFinite(output)) {
            throw new IllegalArgumentException("Neuron output must be finite");
        }
        this.output = output;
    }
}
