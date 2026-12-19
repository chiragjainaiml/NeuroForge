import numpy as np


class SGD:
    """
    Stochastic Gradient Descent optimizer.
    Supports optional Momentum.
    """

    def __init__(self, learning_rate=0.01, momentum=0.0):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0 <= momentum < 1:
            raise ValueError("Momentum must be between 0 and 1.")

        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = {}

    def step(self, parameters):
        """
        parameters: iterable of (parameter_tensor, gradient_array)
        """
        for parameter, gradient in parameters:
            data = parameter.data
            gradient = np.asarray(gradient)

            if data.shape != gradient.shape:
                raise ValueError("Parameter and gradient shapes must match.")

            key = id(parameter)

            if self.momentum > 0:
                if key not in self.velocity:
                    self.velocity[key] = np.zeros_like(data)

                self.velocity[key] = (
                    self.momentum * self.velocity[key]
                    + gradient
                )

                update = self.velocity[key]
            else:
                update = gradient

            data -= self.learning_rate * update

    def zero_state(self):
        self.velocity.clear()