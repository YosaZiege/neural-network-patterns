package org.example.neural.decorator;

import java.io.PrintStream;
import java.util.Objects;
import org.example.neural.model.Layer;

public final class LoggingLayerDecorator extends LayerDecorator {
    private final PrintStream output;

    public LoggingLayerDecorator(Layer wrapped) {
        this(wrapped, System.out);
    }

    public LoggingLayerDecorator(Layer wrapped, PrintStream output) {
        super(wrapped);
        this.output = Objects.requireNonNull(output, "output");
    }

    @Override
    public double[] forward() {
        String layerName = wrapped.getClass().getSimpleName();
        output.println("Executing " + layerName);
        double[] result = super.forward();
        output.println("Completed " + layerName);
        return result;
    }
}
