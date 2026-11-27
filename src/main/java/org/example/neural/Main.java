package org.example.neural;

import java.util.Arrays;
import java.util.logging.ConsoleHandler;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.example.neural.activation.Identity;
import org.example.neural.activation.LegacyActivationAdapter;
import org.example.neural.aspect.LoggingAspect;
import org.example.neural.aspect.SecurityContext;
import org.example.neural.decorator.LoggingLayerDecorator;
import org.example.neural.decorator.TimingLayerDecorator;
import org.example.neural.model.HiddenLayer;
import org.example.neural.model.InputLayer;
import org.example.neural.model.NeuralNetwork;
import org.example.neural.model.OutputLayer;
import org.example.neural.observer.DashboardObserver;

public final class Main {
    private Main() {
    }

    public static void main(String[] args) {
        NeuralNetwork network = new NeuralNetwork(
                new InputLayer(1),
                new HiddenLayer(2, new LegacyActivationAdapter(value -> value)),
                new OutputLayer(1, new Identity()));
        DashboardObserver dashboard = new DashboardObserver();
        network.subscribe(dashboard);
        dashboard.onStateChanged(network.getState());
        double[][] inputs = {{0.0}, {0.5}, {1.0}};
        double[][] targets = {{0.1}, {0.35}, {0.6}};

        try {
            network.predict(new double[]{0.5});
        } catch (IllegalStateException expected) {
            System.out.println(expected.getMessage());
        }
        try {
            network.train(inputs, targets, 1, 0.05);
            throw new IllegalStateException("Security aspect was not woven");
        } catch (SecurityException expected) {
            System.out.println(expected.getMessage());
        }

        SecurityContext.setAuthorized(true);
        try {
            network.fit(inputs, targets, 300, 0.05);
            TimingLayerDecorator timed = new TimingLayerDecorator(
                    new LoggingLayerDecorator(network.getLayers().get(1)));
            network.decorateLayer(1, layer -> timed);
            Logger logger = Logger.getLogger(LoggingAspect.class.getName());
            ConsoleHandler handler = new ConsoleHandler();
            handler.setLevel(Level.FINE);
            logger.setLevel(Level.FINE);
            logger.setUseParentHandlers(false);
            logger.addHandler(handler);
            try {
                System.out.println("Prediction for [0.5]: " + Arrays.toString(network.predict(new double[]{0.5})));
            } finally {
                logger.removeHandler(handler);
                handler.close();
                logger.setLevel(null);
                logger.setUseParentHandlers(true);
            }
            System.out.println("Hidden layer duration: " + timed.getLastDurationNanos() + " ns");
        } finally {
            SecurityContext.setAuthorized(false);
            network.unsubscribe(dashboard);
        }
    }
}
