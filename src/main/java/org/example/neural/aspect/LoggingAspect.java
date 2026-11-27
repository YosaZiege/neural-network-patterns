package org.example.neural.aspect;

import java.util.logging.Logger;
import org.aspectj.lang.JoinPoint;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Before;

@Aspect
public class LoggingAspect {
    private static final Logger LOGGER = Logger.getLogger(LoggingAspect.class.getName());

    @Before("execution(* org.example.neural..*(..)) && !within(org.example.neural.aspect..*)")
    public void logMethodCall(JoinPoint joinPoint) {
        LOGGER.fine(() -> "Calling " + joinPoint.getSignature().toLongString());
    }
}
