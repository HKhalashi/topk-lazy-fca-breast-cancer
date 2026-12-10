"""Run the main vanilla-style and modified Lazy FCA experiments."""

from pathlib import Path

from src.lazy_fca import (
    DEFAULT_K_VALUES,
    evaluate_lazy_fca_cv,
    evaluate_vanilla_lazy_fca_cv,
    load_breast_cancer_data,
)


def main() -> None:
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_breast_cancer_data()
    print(f"Dataset: {X.shape[0]} observations, {X.shape[1]} numerical features")
    print("Label encoding: benign=0, malignant=1")

    print("\nEvaluating vanilla-style Lazy FCA...")
    vanilla_folds, vanilla_summary = evaluate_vanilla_lazy_fca_cv(X, y)
    vanilla_folds.to_csv(output_dir / "vanilla_lazy_fca_folds.csv", index=False)
    vanilla_summary.to_csv(output_dir / "vanilla_lazy_fca_summary.csv", index=False)
    print(vanilla_summary.round(4).to_string(index=False))

    print("\nEvaluating modified Lazy FCA...")
    lazy_folds, lazy_summary = evaluate_lazy_fca_cv(
        X,
        y,
        group_size=5,
        k_values=DEFAULT_K_VALUES,
    )
    lazy_folds.to_csv(output_dir / "lazy_fca_folds.csv", index=False)
    lazy_summary.to_csv(output_dir / "lazy_fca_summary.csv", index=False)
    print(lazy_summary.round(4).to_string(index=False))

    print(f"\nResults saved in: {output_dir.resolve()}")
    print("The additional baseline and interpretability experiments are in the main notebook.")


if __name__ == "__main__":
    main()
