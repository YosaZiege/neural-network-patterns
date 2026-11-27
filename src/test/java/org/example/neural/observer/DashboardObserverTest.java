package org.example.neural.observer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import org.example.neural.activation.Identity;
import org.example.neural.model.InputLayer;
import org.example.neural.model.NeuralNetwork;
import org.example.neural.model.OutputLayer;
import org.junit.Test;

public class DashboardObserverTest {
    @Test
    public void dashboardDisplaysTheReceivedState() {
        NeuralNetwork network = new NeuralNetwork(new InputLayer(1), new OutputLayer(1, new Identity()));
        ByteArrayOutputStream messages = new ByteArrayOutputStream();
        DashboardObserver dashboard = new DashboardObserver(new PrintStream(messages));

        dashboard.onStateChanged(network.getState());

        assertEquals("Dashboard: Construction" + System.lineSeparator(),
                messages.toString(StandardCharsets.UTF_8));
    }

    @Test
    public void dashboardRequiresOutputAndState() {
        assertThrows(NullPointerException.class, () -> new DashboardObserver(null));
        DashboardObserver dashboard = new DashboardObserver(new PrintStream(new ByteArrayOutputStream()));
        assertThrows(NullPointerException.class, () -> dashboard.onStateChanged(null));
    }
}
