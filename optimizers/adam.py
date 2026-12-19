import numpy as np


class Adam:
    """
    Adam optimizer with first and second moment estimates.
    """

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0 <= beta1 < 1:
            raise ValueError("beta1 must be between 0 and 1.")

        if not 0 <= beta2 < 1:
            raise ValueError("beta2 must be between 0 and 1.")

        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, parameters):
        parameters = list(parameters)

        if not parameters:
            return

        self.t += 1

        for parameter, gradient in parameters:
            data = parameter.data
            gradient = np.asarray(gradient)

            if data.shape != gradient.shape:
                raise ValueError("Parameter and gradient shapes must match.")

            key = id(parameter)

            if key not in self.m:
                self.m[key] = np.zeros_like(data)
                self.v[key] = np.zeros_like(data)

            self.m[key] = (
                self.beta1 * self.m[key]
                + (1 - self.beta1) * gradient
            )

            self.v[key] = (
                self.beta2 * self.v[key]
                + (1 - self.beta2) * (gradient ** 2)
            )

            m_corrected = self.m[key] / (1 - self.beta1 ** self.t)
            v_corrected = self.v[key] / (1 - self.beta2 ** self.t)

            data -= (
                self.learning_rate
                * m_corrected
                / (np.sqrt(v_corrected) + self.epsilon)
            )

    def zero_state(self):
        self.m.clear()
        self.v.clear()
        self.t = 0