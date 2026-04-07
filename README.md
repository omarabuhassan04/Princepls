# Principles of Data Science — Housing Price Prediction

A Principles of Data Science project implementing **Linear Regression from scratch** using NumPy to predict housing prices. The project covers two optimization approaches: the **Normal Equation** (closed-form solution) and **Gradient Descent** with both standard and **Adam optimizer** implementations. Model performance is evaluated using Mean Squared Error (MSE) with actual vs. predicted visualizations on the Housing dataset.

## Dataset

- **Source:** `Housing.csv`
- **Target:** `price` — normalized housing price
- **Features:** Area, bedrooms, bathrooms, parking, and binary features (mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea, furnishingstatus)

## Methodology

1. **Preprocessing** — One-hot encoding for categorical columns, MinMax scaling for numerical features
2. **Normal Equation** — Closed-form solution: `θ = (XᵀX)⁻¹Xᵀy`
3. **Gradient Descent** — Iterative optimization with learning rate 0.01 over 100 iterations
4. **Adam Optimizer** — Adaptive moment estimation with β₁=0.9, β₂=0.999
5. **Evaluation** — Mean Squared Error (MSE) and scatter plots of actual vs. predicted values

## Optimization Methods Compared

| Method | Description |
|--------|-------------|
| Normal Equation | Direct closed-form solution — no iterations needed |
| Gradient Descent | Iterative weight updates using gradients |
| Adam Optimizer | Adaptive learning rate with momentum and RMSProp |

## Tools & Libraries

`Python` · `NumPy` · `Pandas` · `Matplotlib` · `Scikit-learn (MinMaxScaler, train_test_split)`

## Repository Structure

```
Princepls/
├── final_prins.py              # Main Python script
├── final abuhassan prins.docx  # Project report
├── med 1(pr.ds) (1)[1].docx   # Course material
└── README.md
```

## Author

**Omar Abuhassan**
