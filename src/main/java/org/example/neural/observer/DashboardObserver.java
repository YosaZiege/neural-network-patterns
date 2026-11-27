package org.example.neural.observer;

import java.io.PrintStream;
import java.util.Objects;
import org.example.neural.model.NetworkState;

public final class DashboardObserver implements NetworkObserver {
    private final PrintStream output;

    public DashboardObserver() {
        this(System.out);
    }

    public DashboardObserver(PrintStream output) {
        this.output = Objects.requireNonNull(output, "output");
    }

    @Override
    public void onStateChanged(NetworkState state) {
        output.println("Dashboard: " + Objects.requireNonNull(state, "state").getName());
    }
}
