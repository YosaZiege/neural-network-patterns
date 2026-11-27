package org.example.neural.aspect;

public final class SecurityContext {
    private static volatile boolean authorized;

    private SecurityContext() {
    }

    public static boolean isAuthorized() {
        return authorized;
    }

    public static void setAuthorized(boolean value) {
        authorized = value;
    }
}
