package org.example.neural.model;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.example.neural.activation.ActivationFunction;
import org.example.neural.activation.Identity;
import org.example.neural.activation.Sigmoid;
import org.example.neural.aspect.SecurityContext;
import org.example.neural.decorator.LoggingLayerDecorator;
import org.example.neural.decorator.TimingLayerDecorator;
import org.example.neural.observer.NetworkObserver;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import static org.junit.Assert.*;

public class NeuralNetworkTest {
    private final double[][] inputs = {{0.0}, {0.5}, {1.0}};
    private final double[][] targets = {{0.1}, {0.35}, {0.6}};

    @Before
    public void authorizeTraining() {
        SecurityContext.setAuthorized(true);
    }

    @After
    public void clearAuthorization() {
        SecurityContext.setAuthorized(false);
    }

    @Test
    public void constructsTheFullyConnectedExamExample() {
        NeuralNetwork network = new NeuralNetwork(
                new InputLayer(3), new HiddenLayer(5, new Sigmoid()), new OutputLayer(2, new Sigmoid()));
        assertEquals("Construction", network.getState().getName());
        List<Layer> layers = network.getLayers();
        assertEquals(3, layers.size());
        for (int layerIndex = 1; layerIndex < layers.size(); layerIndex++) {
            List<Neuron> previous = layers.get(layerIndex - 1).getNeurons();
            for (Neuron neuron : layers.get(layerIndex).getNeurons()) {
                assertEquals(previous.size(), neuron.getIncomingConnections().size());
                for (int sourceIndex = 0; sourceIndex < previous.size(); sourceIndex++) {
                    Connection connection = neuron.getIncomingConnections().get(sourceIndex);
                    assertSame(previous.get(sourceIndex), connection.getSource());
                    assertSame(neuron, connection.getDestination());
                    assertTrue(connection.getWeight() >= 0 && connection.getWeight() <= 1);
                }
            }
        }
        assertThrows(UnsupportedOperationException.class, () -> layers.clear());
        assertThrows(UnsupportedOperationException.class, () -> layers.get(0).getNeurons().clear());
    }

    @Test
    public void predictionRequiresTraining() {
        NeuralNetwork network = network();
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0.5}));
    }

    @Test
    public void predictsWeightedSumsThroughHiddenLayers() {
        HiddenLayer hidden = new HiddenLayer(2, new Identity());
        OutputLayer output = new OutputLayer(1, new Identity());
        NeuralNetwork network = new NeuralNetwork(new InputLayer(2), hidden, output);
        configure(hidden.getNeurons().get(0), 0.1, 0.2, 0.3);
        configure(hidden.getNeurons().get(1), -0.2, 0.4, 0.5);
        configure(output.getNeurons().get(0), 0.05, 0.6, 0.7);
        network.train(new double[][]{{1, 2}}, new double[][]{{1.43}}, 1, 0.01);

        assertArrayEquals(new double[]{1.43}, network.predict(new double[]{1, 2}), 1.0e-12);
    }

    @Test
    public void learnsWeightsAndBiasesFromData() {
        NeuralNetwork network = network();
        Neuron output = network.getLayers().get(1).getNeurons().get(0);
        double originalWeight = output.getIncomingConnections().get(0).getWeight();
        network.train(inputs, targets, 300, 0.1);

        assertEquals("Trained", network.getState().getName());
        assertEquals(0.1, network.predict(new double[]{0})[0], 1.0e-4);
        assertEquals(0.6, network.predict(new double[]{1})[0], 1.0e-4);
        assertEquals(0.225, network.predict(new double[]{0.25})[0], 1.0e-4);
        assertNotEquals(originalWeight, output.getIncomingConnections().get(0).getWeight(), 1.0e-6);
        assertNotEquals(0.0, output.getBias(), 1.0e-6);
    }

    @Test
    public void backpropagatesIntoHiddenLayers() {
        HiddenLayer hidden = new HiddenLayer(2, new Sigmoid());
        NeuralNetwork network = new NeuralNetwork(new InputLayer(1), hidden, new OutputLayer(1, new Identity()));
        Connection connection = hidden.getNeurons().get(0).getIncomingConnections().get(0);
        double weight = connection.getWeight();
        network.train(inputs, targets, 1, 0.1);
        double earlyLoss = loss(network);
        network.train(inputs, targets, 1000, 0.1);

        assertNotEquals(weight, connection.getWeight(), 1.0e-5);
        assertTrue(loss(network) < earlyLoss / 10);
    }

    @Test
    public void returnsMultipleOutputsAndDoesNotExposeOutputStorage() {
        NeuralNetwork network = new NeuralNetwork(new InputLayer(1), new OutputLayer(2, new Identity()));
        network.fit(new double[][]{{0}}, new double[][]{{0.2, 0.4}}, 200, 0.1);
        double[] prediction = network.predict(new double[]{0});
        assertArrayEquals(new double[]{0.2, 0.4}, prediction, 1.0e-8);
        prediction[0] = 99;
        assertArrayEquals(new double[]{0.2, 0.4}, network.predict(new double[]{0}), 1.0e-8);
    }

    @Test
    public void notifiesObserversForTrainingAndFitAndSupportsUnsubscription() {
        NeuralNetwork network = network();
        List<String> states = new ArrayList<>();
        NetworkObserver observer = state -> states.add(state.getName());
        network.subscribe(observer);
        network.subscribe(observer);
        network.train(inputs, targets, 1, 0.1);
        network.fit(inputs, targets, 1, 0.1);
        assertEquals(List.of("Training", "Trained", "Training", "Trained"), states);
        network.unsubscribe(observer);
        network.train(inputs, targets, 1, 0.1);
        assertEquals(4, states.size());
    }

    @Test
    public void trainingStateRejectsPredictionAndReentrantTraining() {
        NeuralNetwork network = network();
        AtomicInteger trainingEvents = new AtomicInteger();
        network.subscribe(state -> {
            if (state instanceof TrainingState) {
                trainingEvents.incrementAndGet();
                assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0.5}));
                assertThrows(IllegalStateException.class, () -> network.train(inputs, targets, 1, 0.1));
            }
        });
        network.train(inputs, targets, 1, 0.1);
        assertEquals(1, trainingEvents.get());
    }

    @Test
    public void observersCanUnsubscribeDuringNotification() {
        NeuralNetwork network = network();
        AtomicInteger notifications = new AtomicInteger();
        NetworkObserver observer = new NetworkObserver() {
            @Override
            public void onStateChanged(NetworkState state) {
                notifications.incrementAndGet();
                network.unsubscribe(this);
            }
        };
        network.subscribe(observer);
        network.train(inputs, targets, 1, 0.1);
        assertEquals(1, notifications.get());
    }

    @Test
    public void restoresParametersAndStateWhenTrainingFailsAfterAnUpdate() {
        AtomicInteger derivatives = new AtomicInteger();
        ActivationFunction failing = new ActivationFunction() {
            @Override
            public double apply(double value) {
                return value;
            }

            @Override
            public double derivative(double value) {
                if (derivatives.incrementAndGet() == 2) {
                    throw new ArithmeticException("Derivative failed");
                }
                return 1;
            }
        };
        OutputLayer output = new OutputLayer(1, failing);
        NeuralNetwork network = new NeuralNetwork(new InputLayer(1), output);
        Neuron neuron = output.getNeurons().get(0);
        double weight = neuron.getIncomingConnections().get(0).getWeight();
        List<String> states = new ArrayList<>();
        network.subscribe(state -> states.add(state.getName()));

        assertThrows(ArithmeticException.class,
                () -> network.train(new double[][]{{1}, {1}}, new double[][]{{0}, {0}}, 1, 0.1));
        assertEquals("Construction", network.getState().getName());
        assertEquals(List.of("Training", "Construction"), states);
        assertEquals(0, neuron.getBias(), 0);
        assertEquals(weight, neuron.getIncomingConnections().get(0).getWeight(), 0);
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{1}));
    }

    @Test
    public void rejectsNonFiniteGradientsWithoutLosingTheTrainedState() {
        NeuralNetwork network = network();
        network.train(inputs, targets, 1, 0.1);
        Neuron neuron = network.getLayers().get(1).getNeurons().get(0);
        double prediction = network.predict(new double[]{0.5})[0];
        neuron.setActivationFunction(new ActivationFunction() {
            @Override
            public double apply(double value) {
                return value;
            }

            @Override
            public double derivative(double value) {
                return Double.NaN;
            }
        });
        assertThrows(ArithmeticException.class, () -> network.train(inputs, targets, 1, 0.1));
        assertEquals("Trained", network.getState().getName());
        assertEquals(prediction, network.predict(new double[]{0.5})[0], 0);
    }

    @Test
    public void combinesDecoratorsDynamicallyWithoutChangingPredictions() {
        NeuralNetwork network = network();
        network.train(inputs, targets, 1, 0.1);
        double[] expected = network.predict(new double[]{0.5});
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TimingLayerDecorator timed = new TimingLayerDecorator(new LoggingLayerDecorator(
                network.getLayers().get(1), new PrintStream(bytes)));
        network.decorateLayer(1, layer -> timed);
        network.decorateLayer(0, TimingLayerDecorator::new);
        assertArrayEquals(expected, network.predict(new double[]{0.5}), 0);
        assertTrue(bytes.toString().contains("Executing OutputLayer"));
        assertTrue(timed.getLastDurationNanos() >= 0);
        assertThrows(IllegalArgumentException.class,
                () -> network.decorateLayer(1, layer -> new OutputLayer(1, new Identity())));
    }

    @Test
    public void boundsWeightsDuringTraining() {
        NeuralNetwork network = network();
        network.train(new double[][]{{10}}, new double[][]{{-100}}, 1, 0.1);
        Connection connection = network.getLayers().get(1).getNeurons().get(0).getIncomingConnections().get(0);
        assertEquals(0, connection.getWeight(), 0);
        network.train(new double[][]{{10}}, new double[][]{{100}}, 1, 0.1);
        assertEquals(1, connection.getWeight(), 0);
    }

    @Test
    public void rejectsInvalidTrainingDataBeforeAnyStateChange() {
        NeuralNetwork network = network();
        List<String> states = new ArrayList<>();
        network.subscribe(state -> states.add(state.getName()));
        assertThrows(IllegalArgumentException.class, () -> network.train(null, targets, 1, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(new double[0][], new double[0][], 1, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(inputs, new double[][]{{0}}, 1, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(new double[][]{{1, 2}}, new double[][]{{0}}, 1, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(new double[][]{{1}}, new double[][]{{Double.NaN}}, 1, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(inputs, targets, 0, 0.1));
        assertThrows(IllegalArgumentException.class, () -> network.train(inputs, targets, 1, 0));
        assertThrows(IllegalArgumentException.class, () -> network.train(inputs, targets, 1, Double.POSITIVE_INFINITY));
        assertTrue(states.isEmpty());
        assertEquals("Construction", network.getState().getName());
    }

    @Test
    public void validatesPredictionDimensionsAndValues() {
        NeuralNetwork network = network();
        network.train(inputs, targets, 1, 0.1);
        assertThrows(IllegalArgumentException.class, () -> network.predict(null));
        assertThrows(IllegalArgumentException.class, () -> network.predict(new double[]{1, 2}));
        assertThrows(IllegalArgumentException.class, () -> network.predict(new double[]{Double.NaN}));
        assertThrows(IllegalArgumentException.class, () -> network.predict(new double[]{Double.POSITIVE_INFINITY}));
    }

    @Test
    public void rejectsInvalidArchitectures() {
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetwork(new InputLayer(1)));
        assertThrows(IllegalArgumentException.class,
                () -> new NeuralNetwork(new OutputLayer(1, new Identity()), new InputLayer(1)));
        assertThrows(IllegalArgumentException.class,
                () -> new NeuralNetwork(new InputLayer(1), new InputLayer(1), new OutputLayer(1, new Identity())));
        assertThrows(IllegalArgumentException.class, () -> new InputLayer(0));
    }

    private NeuralNetwork network() {
        return new NeuralNetwork(new InputLayer(1), new OutputLayer(1, new Identity()));
    }

    private void configure(Neuron neuron, double bias, double... weights) {
        neuron.setBias(bias);
        for (int index = 0; index < weights.length; index++) {
            neuron.getIncomingConnections().get(index).setWeight(weights[index]);
        }
    }

    private double loss(NeuralNetwork network) {
        double sum = 0;
        for (int index = 0; index < inputs.length; index++) {
            double error = network.predict(inputs[index])[0] - targets[index][0];
            sum += error * error;
        }
        return sum;
    }
}
