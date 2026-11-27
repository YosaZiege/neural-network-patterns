package org.example.neural.activation;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import org.example.neural.model.Neuron;
import org.junit.Test;

public class ActivationTest {
    @Test
    public void identityPreservesValuesAndHasUnitDerivative() {
        ActivationFunction activation = new Identity();

        assertEquals(-4.5, activation.apply(-4.5), 0.0);
        assertEquals(0.0, activation.apply(0.0), 0.0);
        assertEquals(6.0, activation.apply(6.0), 0.0);
        assertEquals(1.0, activation.derivative(-4.5), 0.0);
    }

    @Test
    public void sigmoidHandlesLargeInputsAndHasCorrectDerivative() {
        ActivationFunction activation = new Sigmoid();

        assertEquals(0.5, activation.apply(0.0), 0.0);
        assertEquals(0.25, activation.derivative(0.0), 0.0);
        assertEquals(0.0, activation.apply(-1_000.0), 0.0);
        assertEquals(1.0, activation.apply(1_000.0), 0.0);
        assertEquals(1.0, activation.apply(3.0) + activation.apply(-3.0), 1.0e-15);
        double numericalDerivative = (activation.apply(2.0 + 1.0e-5)
                - activation.apply(2.0 - 1.0e-5)) / 2.0e-5;
        assertEquals(numericalDerivative, activation.derivative(2.0), 1.0e-9);
    }

    @Test
    public void adapterInvokesLegacyInterfaceAndProvidesTrainingDerivative() {
        ActivationFunction adapter = new LegacyActivationAdapter(input -> input * input + 2.0);

        assertEquals(11.0, adapter.apply(3.0), 0.0);
        assertEquals(6.0, adapter.derivative(3.0), 1.0e-8);
        assertEquals(-4.0, adapter.derivative(-2.0), 1.0e-8);
        assertThrows(NullPointerException.class, () -> new LegacyActivationAdapter(null));
    }

    @Test
    public void neuronActivationCanBeReplacedDynamically() {
        Neuron neuron = new Neuron(new Identity(), -2.0);

        assertEquals(-2.0, neuron.compute(), 0.0);
        neuron.setActivationFunction(new Sigmoid());
        assertEquals(1.0 / (1.0 + Math.exp(2.0)), neuron.compute(), 1.0e-15);
        assertEquals(-2.0, neuron.getBias(), 0.0);
        neuron.setActivationFunction(new LegacyActivationAdapter(Math::tanh));
        assertEquals(Math.tanh(0.8), neuron.getActivationFunction().apply(0.8), 0.0);
        assertThrows(NullPointerException.class, () -> neuron.setActivationFunction(null));
    }
}
