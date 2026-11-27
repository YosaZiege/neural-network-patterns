package org.example.neural.aspect;

import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Before;
import org.aspectj.lang.annotation.DeclarePrecedence;

@Aspect
@DeclarePrecedence("org.example.neural.aspect.SecurityAspect, org.example.neural.aspect.LoggingAspect, *")
public class SecurityAspect {
    @Before("execution(public void org.example.neural.model.NeuralNetwork.train(..)) || "
            + "execution(public void org.example.neural.model.NeuralNetwork.fit(..))")
    public void checkAuthorization() {
        if (!SecurityContext.isAuthorized()) {
            throw new SecurityException("Training requires authorization");
        }
    }
}
