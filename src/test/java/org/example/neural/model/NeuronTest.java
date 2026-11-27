package org.example.neural.model;

import org.example.neural.activation.Identity;
import org.junit.Test;

import static org.junit.Assert.*;

public class NeuronTest {
    @Test
    public void computesWeightedInputsWithBias() {
        Neuron first = new Neuron(new Identity(), 0);
        Neuron second = new Neuron(new Identity(), 0);
        Neuron destination = new Neuron(new Identity(), -0.2);
        first.setOutput(2);
        second.setOutput(3);
        new Connection(first, destination, 0.25);
        new Connection(second, destination, 0.5);
        assertEquals(1.8, destination.compute(), 1.0e-12);
        assertEquals(1.8, destination.getWeightedInput(), 1.0e-12);
    }

    @Test
    public void validatesConnectionsAndNumericParameters() {
        Neuron source = new Neuron(new Identity(), 0);
        Neuron destination = new Neuron(new Identity(), 0);
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, source, 0.5));
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, -0.1));
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, 1.1));
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, Double.NaN));
        Connection connection = new Connection(source, destination, 0.5);
        assertThrows(IllegalArgumentException.class, () -> connection.setWeight(Double.POSITIVE_INFINITY));
        assertEquals(0.5, connection.getWeight(), 0);
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, 0.2));
        assertThrows(IllegalArgumentException.class, () -> source.setBias(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> source.setOutput(Double.POSITIVE_INFINITY));
        assertThrows(UnsupportedOperationException.class, () -> destination.getIncomingConnections().clear());
    }
}
