package org.example.neural.model;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.Set;
import java.util.function.UnaryOperator;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.example.neural.observer.NetworkObserver;

public final class NeuralNetwork {
    private static final Logger LOGGER = Logger.getLogger(NeuralNetwork.class.getName());
    private final List<Layer> layers;
    private final Set<NetworkObserver> observers = new LinkedHashSet<>();
    private NetworkState state = new ConstructionState();

    public NeuralNetwork(Layer... layers) {
        if (layers == null || layers.length < 2) {
            throw new IllegalArgumentException("A network needs input and output layers");
        }
        this.layers = new ArrayList<>(List.of(layers));
        if (!(layers[0] instanceof InputLayer) || !(layers[layers.length - 1] instanceof OutputLayer)) {
            throw new IllegalArgumentException("First and last layers must be input and output layers");
        }
        Set<Neuron> seenNeurons = new LinkedHashSet<>();
        for (int index = 0; index < layers.length; index++) {
            if (index > 0 && index < layers.length - 1 && !(layers[index] instanceof HiddenLayer)) {
                throw new IllegalArgumentException("Middle layers must be hidden layers");
            }
            for (Neuron neuron : layers[index].getNeurons()) {
                if (!seenNeurons.add(neuron) || !neuron.getIncomingConnections().isEmpty()) {
                    throw new IllegalArgumentException("Layers must contain distinct, unconnected neurons");
                }
            }
        }
        Random random = new Random(42);
        for (int index = 1; index < layers.length; index++) {
            for (Neuron destination : layers[index].getNeurons()) {
                for (Neuron source : layers[index - 1].getNeurons()) {
                    new Connection(source, destination, 0.1 + 0.8 * random.nextDouble());
                }
            }
        }
    }

    public NetworkState getState() {
        return state;
    }

    public List<Layer> getLayers() {
        return List.copyOf(layers);
    }

    public void subscribe(NetworkObserver observer) {
        observers.add(Objects.requireNonNull(observer, "observer"));
    }

    public void unsubscribe(NetworkObserver observer) {
        observers.remove(observer);
    }

    public void decorateLayer(int index, UnaryOperator<Layer> decoration) {
        if (state instanceof TrainingState) {
            throw new IllegalStateException("Layers cannot change during training");
        }
        Layer original = layers.get(index);
        Layer decorated = Objects.requireNonNull(
                Objects.requireNonNull(decoration, "decoration").apply(original), "decorated layer");
        if (!decorated.getNeurons().equals(original.getNeurons())) {
            throw new IllegalArgumentException("A decorator must preserve the layer's neurons");
        }
        layers.set(index, decorated);
    }

    public double[] predict(double[] input) {
        state.validatePrediction();
        validateVector(input, layers.get(0).getNeurons().size(), "input");
        return forward(input);
    }

    public void fit(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        train(inputs, targets, epochs, learningRate);
    }

    public void train(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        state.validateTraining();
        validateTrainingData(inputs, targets, epochs, learningRate);
        Map<Neuron, Double> previousBiases = new LinkedHashMap<>();
        Map<Connection, Double> previousWeights = new LinkedHashMap<>();
        for (Layer layer : layers) {
            for (Neuron neuron : layer.getNeurons()) {
                previousBiases.put(neuron, neuron.getBias());
                for (Connection connection : neuron.getIncomingConnections()) {
                    previousWeights.put(connection, connection.getWeight());
                }
            }
        }
        NetworkState previousState = state;
        changeState(new TrainingState());
        try {
            for (int epoch = 0; epoch < epochs; epoch++) {
                for (int sample = 0; sample < inputs.length; sample++) {
                    forward(inputs[sample]);
                    updateParameters(targets[sample], learningRate);
                }
            }
            changeState(new TrainedState());
        } catch (RuntimeException | Error failure) {
            previousBiases.forEach(Neuron::setBias);
            previousWeights.forEach(Connection::setWeight);
            changeState(previousState);
            throw failure;
        }
    }

    private double[] forward(double[] input) {
        List<Neuron> inputNeurons = layers.get(0).getNeurons();
        for (int index = 0; index < input.length; index++) {
            inputNeurons.get(index).setOutput(input[index]);
        }
        double[] result = null;
        for (Layer layer : layers) {
            result = layer.forward();
        }
        return result;
    }

    private void updateParameters(double[] target, double learningRate) {
        double[][] deltas = new double[layers.size()][];
        for (int layerIndex = layers.size() - 1; layerIndex > 0; layerIndex--) {
            List<Neuron> neurons = layers.get(layerIndex).getNeurons();
            deltas[layerIndex] = new double[neurons.size()];
            for (int neuronIndex = 0; neuronIndex < neurons.size(); neuronIndex++) {
                Neuron neuron = neurons.get(neuronIndex);
                double error = 0;
                if (layerIndex == layers.size() - 1) {
                    error = neuron.getOutput() - target[neuronIndex];
                } else {
                    List<Neuron> nextNeurons = layers.get(layerIndex + 1).getNeurons();
                    for (int nextIndex = 0; nextIndex < nextNeurons.size(); nextIndex++) {
                        Connection connection = nextNeurons.get(nextIndex).getIncomingConnections().get(neuronIndex);
                        error += connection.getWeight() * deltas[layerIndex + 1][nextIndex];
                    }
                }
                deltas[layerIndex][neuronIndex] = error
                        * neuron.getActivationFunction().derivative(neuron.getWeightedInput());
                if (!Double.isFinite(deltas[layerIndex][neuronIndex])) {
                    throw new ArithmeticException("Training produced a non-finite gradient");
                }
            }
        }
        for (int layerIndex = 1; layerIndex < layers.size(); layerIndex++) {
            List<Neuron> neurons = layers.get(layerIndex).getNeurons();
            for (int neuronIndex = 0; neuronIndex < neurons.size(); neuronIndex++) {
                Neuron neuron = neurons.get(neuronIndex);
                double adjustment = learningRate * deltas[layerIndex][neuronIndex];
                neuron.setBias(neuron.getBias() - adjustment);
                for (Connection connection : neuron.getIncomingConnections()) {
                    double weight = connection.getWeight() - adjustment * connection.getSource().getOutput();
                    if (!Double.isFinite(weight)) {
                        throw new ArithmeticException("Training produced a non-finite weight");
                    }
                    connection.setWeight(Math.max(0, Math.min(1, weight)));
                }
            }
        }
    }

    private void validateTrainingData(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        if (inputs == null || targets == null || inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException("Inputs and targets must contain matching, nonempty samples");
        }
        if (epochs <= 0 || !Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("Epochs and learning rate must be positive and finite");
        }
        int inputSize = layers.get(0).getNeurons().size();
        int outputSize = layers.get(layers.size() - 1).getNeurons().size();
        for (int sample = 0; sample < inputs.length; sample++) {
            validateVector(inputs[sample], inputSize, "input");
            validateVector(targets[sample], outputSize, "target");
        }
    }

    private void validateVector(double[] vector, int size, String name) {
        if (vector == null || vector.length != size) {
            throw new IllegalArgumentException(name + " must have length " + size);
        }
        for (double value : vector) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException(name + " values must be finite");
            }
        }
    }

    private void changeState(NetworkState nextState) {
        state = nextState;
        for (NetworkObserver observer : List.copyOf(observers)) {
            try {
                observer.onStateChanged(nextState);
            } catch (RuntimeException failure) {
                LOGGER.log(Level.WARNING, "State observer failed", failure);
            }
        }
    }
}
