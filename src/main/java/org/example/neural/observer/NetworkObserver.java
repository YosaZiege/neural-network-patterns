package org.example.neural.observer;

import org.example.neural.model.NetworkState;

@FunctionalInterface
public interface NetworkObserver {
    void onStateChanged(NetworkState state);
}
