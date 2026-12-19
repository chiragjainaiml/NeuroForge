from models.neural_network import NeuralNetwork


def main():
    model = (
        NeuralNetwork()
        .add_dense(3, 4, seed=42)
        .add_activation("relu")
        .add_dense(4, 2, seed=43)
        .add_activation("softmax")
    )

    model.summary()

    sample_input = [0.5, 0.8, 0.2]
    prediction = model(sample_input)

    print("\nInput:", sample_input)
    print("Prediction probabilities:", prediction.data)
    print("Probability total:", prediction.data.sum())


if __name__ == "__main__":
    main()