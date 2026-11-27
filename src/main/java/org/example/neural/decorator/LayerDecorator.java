package org.example.neural.decorator;

import java.util.Objects;
import org.example.neural.model.Layer;

public abstract class LayerDecorator extends Layer {
    protected final Layer wrapped;

    protected LayerDecorator(Layer wrapped) {
        super(Objects.requireNonNull(wrapped, "wrapped").getNeurons());
        this.wrapped = wrapped;
    }

    @Override
    public double[] forward() {
        return wrapped.forward();
    }
}
