package org.example.neural.model;

public interface NetworkState {
    String getName();

    default void validateTraining() {
        throw new IllegalStateException("Training is unavailable in state " + getName());
    }

    default void validatePrediction() {
        throw new IllegalStateException("Prediction is unavailable in state " + getName());
    }
}
