package org.example.neural.decorator;

import org.example.neural.model.Layer;

public final class TimingLayerDecorator extends LayerDecorator {
    private long lastDurationNanos;

    public TimingLayerDecorator(Layer wrapped) {
        super(wrapped);
    }

    @Override
    public double[] forward() {
        long start = System.nanoTime();
        try {
            return super.forward();
        } finally {
            lastDurationNanos = System.nanoTime() - start;
        }
    }

    public long getLastDurationNanos() {
        return lastDurationNanos;
    }
}
