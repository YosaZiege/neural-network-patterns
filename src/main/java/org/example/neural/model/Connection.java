package org.example.neural.model;

import java.util.Objects;

public final class Connection {
    private final Neuron source;
    private final Neuron destination;
    private double weight;

    public Connection(Neuron source, Neuron destination, double weight) {
        this.source = Objects.requireNonNull(source, "source");
        this.destination = Objects.requireNonNull(destination, "destination");
        if (source == destination) {
            throw new IllegalArgumentException("A neuron cannot connect to itself");
        }
        setWeight(weight);
        destination.addIncomingConnection(this);
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getDestination() {
        return destination;
    }

    public double getWeight() {
        return weight;
    }

    public void setWeight(double weight) {
        if (!Double.isFinite(weight) || weight < 0 || weight > 1) {
            throw new IllegalArgumentException("Weight must be between 0 and 1");
        }
        this.weight = weight;
    }
}
