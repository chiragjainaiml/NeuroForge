"""Final NeuroForge release smoke checks."""

import importlib


MODULES = [
    "core.tensor",
    "core.layers",
    "core.autograd",
    "data.pipeline",
    "models.neural_network",
    "models.torch_model",
    "optimizers.sgd",
    "optimizers.adam",
    "preprocessing.feature_scaler",
    "training.workflow",
    "training.model_io",
    "training.classification_metrics",
]


def main():
    print("NEUROFORGE FINAL RELEASE CHECK")
    print("-" * 40)

    for module_name in MODULES:
        importlib.import_module(module_name)
        print(f"[PASS] {module_name}")

    print("-" * 40)
    print(f"Imported modules: {len(MODULES)}")
    print("FINAL RELEASE SMOKE CHECK: PASSED")


if __name__ == "__main__":
    main()
