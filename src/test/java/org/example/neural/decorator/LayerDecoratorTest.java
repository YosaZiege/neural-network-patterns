package org.example.neural.decorator;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import org.example.neural.model.InputLayer;
import org.example.neural.model.Layer;
import org.junit.Test;

public class LayerDecoratorTest {
    @Test
    public void decoratorsComposeWithoutChangingNeuronIdentityOrOutput() {
        InputLayer input = new InputLayer(2);
        input.getNeurons().get(0).setOutput(0.25);
        input.getNeurons().get(1).setOutput(-0.5);
        ByteArrayOutputStream messages = new ByteArrayOutputStream();
        TimingLayerDecorator decorated = new TimingLayerDecorator(
                new LoggingLayerDecorator(input, new PrintStream(messages, true, StandardCharsets.UTF_8)));

        assertArrayEquals(new double[] {0.25, -0.5}, decorated.forward(), 0.0);
        assertSame(input.getNeurons().get(0), decorated.getNeurons().get(0));
        assertTrue(decorated.getLastDurationNanos() >= 0);
        String log = messages.toString(StandardCharsets.UTF_8);
        assertTrue(log.contains("Executing InputLayer"));
        assertTrue(log.contains("Completed InputLayer"));
    }

    @Test
    public void decoratorOrderCanBeChangedAtRuntime() {
        InputLayer input = new InputLayer(1);
        input.getNeurons().get(0).setOutput(0.75);
        TimingLayerDecorator timed = new TimingLayerDecorator(input);
        ByteArrayOutputStream messages = new ByteArrayOutputStream();
        Layer logged = new LoggingLayerDecorator(timed, new PrintStream(messages));

        assertArrayEquals(new double[] {0.75}, logged.forward(), 0.0);
        assertTrue(messages.toString(StandardCharsets.UTF_8).contains("TimingLayerDecorator"));
        assertTrue(timed.getLastDurationNanos() >= 0);
    }

    @Test
    public void timingPropagatesFailureAndStillRecordsElapsedTime() {
        IllegalStateException failure = new IllegalStateException("forward failed");
        Layer failing = new LayerDecorator(new InputLayer(1)) {
            @Override
            public double[] forward() {
                throw failure;
            }
        };
        TimingLayerDecorator timed = new TimingLayerDecorator(failing);

        assertSame(failure, assertThrows(IllegalStateException.class, timed::forward));
        assertTrue(timed.getLastDurationNanos() >= 0);
    }

    @Test
    public void decoratorsRequireWrappedLayerAndLoggingDestination() {
        assertThrows(NullPointerException.class, () -> new TimingLayerDecorator(null));
        assertThrows(NullPointerException.class, () -> new LoggingLayerDecorator(new InputLayer(1), null));
    }
}
