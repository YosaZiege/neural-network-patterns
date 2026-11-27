package org.example.neural.aspect;

import java.util.ArrayList;
import java.util.List;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.example.neural.activation.Identity;
import org.example.neural.model.InputLayer;
import org.example.neural.model.NeuralNetwork;
import org.example.neural.model.OutputLayer;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

public class AspectTest {
    private final double[][] inputs = {{0.0}, {1.0}};
    private final double[][] targets = {{0.0}, {0.5}};

    @Before
    @After
    public void resetAuthorization() {
        SecurityContext.setAuthorized(false);
    }

    @Test
    public void unauthorizedTrainingIsStoppedBeforeStateChanges() {
        NeuralNetwork network = network();

        assertThrows(SecurityException.class, () -> network.train(inputs, targets, 2, 0.1));
        assertEquals("Construction", network.getState().getName());
    }

    @Test
    public void fitCannotBypassAuthorization() {
        NeuralNetwork network = network();

        assertThrows(SecurityException.class, () -> network.fit(inputs, targets, 2, 0.1));
        assertEquals("Construction", network.getState().getName());
    }

    @Test
    public void authorizedTrainingAndFitAreAllowed() {
        NeuralNetwork network = network();
        SecurityContext.setAuthorized(true);

        network.train(inputs, targets, 2, 0.1);
        assertEquals("Trained", network.getState().getName());
        network.fit(inputs, targets, 2, 0.1);
        assertEquals("Trained", network.getState().getName());
    }

    @Test
    public void revokingAuthorizationProtectsAnAlreadyTrainedNetwork() {
        NeuralNetwork network = network();
        SecurityContext.setAuthorized(true);
        network.train(inputs, targets, 2, 0.1);
        double prediction = network.predict(new double[]{0.5})[0];
        SecurityContext.setAuthorized(false);

        assertThrows(SecurityException.class, () -> network.train(inputs, targets, 2, 0.1));
        assertEquals("Trained", network.getState().getName());
        assertEquals(prediction, network.predict(new double[]{0.5})[0], 0.0);
    }

    @Test
    public void wovenAspectLogsApplicationMethods() {
        Logger logger = Logger.getLogger(LoggingAspect.class.getName());
        Level previousLevel = logger.getLevel();
        boolean previousParentHandlers = logger.getUseParentHandlers();
        List<String> messages = new ArrayList<>();
        Handler handler = new Handler() {
            @Override
            public void publish(LogRecord record) {
                messages.add(record.getMessage());
            }

            @Override
            public void flush() {
            }

            @Override
            public void close() {
            }
        };
        handler.setLevel(Level.FINE);
        logger.setLevel(Level.FINE);
        logger.setUseParentHandlers(false);
        logger.addHandler(handler);
        try {
            NeuralNetwork network = network();
            SecurityContext.setAuthorized(true);
            network.train(inputs, targets, 1, 0.1);
            network.predict(new double[]{0.5});

            assertTrue(messages.stream().anyMatch(message -> message.contains("NeuralNetwork.train(")));
            assertTrue(messages.stream().anyMatch(message -> message.contains("NeuralNetwork.predict(")));
            assertTrue(messages.stream().anyMatch(message -> message.contains("Identity.apply(")));
        } finally {
            logger.removeHandler(handler);
            logger.setLevel(previousLevel);
            logger.setUseParentHandlers(previousParentHandlers);
        }
    }

    private NeuralNetwork network() {
        return new NeuralNetwork(new InputLayer(1), new OutputLayer(1, new Identity()));
    }
}
