# California Housing Price ML Prediction from Scratch

## 📊 Project Overview

This project implements **Linear Regression from scratch** using gradient descent to predict housing prices in California. The implementation includes polynomial feature engineering and demonstrates the fundamental concepts of machine learning without relying on high-level libraries for the core algorithm.

## 🎯 Features

- **From-Scratch Implementation**: Custom implementation of linear regression using only NumPy
- **Polynomial Feature Engineering**: Creates quadratic and cubic features for better model performance
- **Standard Scaling**: Normalizes features for improved gradient descent convergence
- **Gradient Descent Optimization**: Implements batch gradient descent with configurable learning rate
- **Comprehensive Visualizations**: 
  - Error reduction over iterations
  - Actual vs Predicted price comparison
  - Feature distribution histograms

## 🔧 Implementation Details

### Dataset
- **Source**: scikit-learn's California Housing dataset
- **Features**: 8 original features (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
- **Target**: Median house value (in hundreds of thousands of dollars)
- **Samples**: 20,640 housing blocks

### Algorithm Components

1. **Hypothesis Function**
   ```python
   h(X) = X · θ
   ```
   Where X includes bias term (column of ones) and θ are the parameters

2. **Error Function (Sum of Squared Errors)**
   ```python
   E(θ) = Σ(h(X) - y)² = Σ(ŷ - y)²
   ```
   Note: The code uses SSE for error tracking, not MSE

3. **Gradient Computation**
   ```python
   ∇E(θ) = (2/m) · X^T · (h(X) - y)
   ```
   Where m is the number of samples

4. **Gradient Descent Update Rule**
   ```python
   θ = θ - α · ∇E(θ)
   ```
   Where α is the learning rate (0.1)

### Feature Engineering
- Original features are expanded with polynomial terms (squared and cubed)
- Total features after engineering: 24 (8 original × 3 polynomial degrees)

### Hyperparameters
- **Learning Rate (α)**: 0.1
- **Iterations**: 100
- **Batch Size**: Full dataset (Batch Gradient Descent)
- **Initial Weights**: Zero initialization for all θ values
- **Feature Scaling**: Standard normalization (z-score)
- **Bias Term**: Added as first column (column of ones)

## 📈 Results

The model successfully learns to predict housing prices with:
- Decreasing error over iterations (visualized in error graph)
- Good correlation between actual and predicted prices
- Convergence achieved within 100 iterations

## 🎨 Visualizations

### 1. Error Reduction Graph
Shows how the cost function decreases over iterations, demonstrating successful learning.

### 2. Actual vs Predicted Prices
Scatter plot comparing real housing prices against model predictions, with a reference diagonal line for perfect predictions.

### 3. Feature Distributions
Histograms showing the distribution of each feature in the dataset.

## 🧮 Mathematical Foundation

The project implements the following mathematical concepts:

- **Linear Hypothesis with Bias**: `ŷ = θ₀ + θ₁x₁ + θ₂x₂ + ... + θₙxₙ`
  - θ₀ is the bias/intercept term (added via column of ones)
  - θ₁...θₙ are weights for each feature

- **Polynomial Feature Expansion**: 
  - For each original feature x: creates `x, x², x³`
  - Transforms 8 features → 24 features (8 × 3)

- **Sum of Squared Errors (SSE)**:
  ```
  E(θ) = Σᵢ₌₁ᵐ (ŷᵢ - yᵢ)²
  ```

- **Gradient Computation**: 
  ```
  ∇E(θ) = (2/m) · X^T · (Xθ - y)
  ```
  Note: The gradient uses mean normalization (dividing by m) even though error uses SSE

- **Standard Scaling (Z-score Normalization)**: 
  ```
  x_scaled = (x - μ) / σ
  ```
  Where μ is mean and σ is standard deviation

## 💡 Key Learning Points

1. **Gradient Descent Convergence**: The error graph shows smooth convergence, indicating appropriate learning rate selection
2. **Feature Engineering Impact**: Polynomial features help capture non-linear relationships in housing data
3. **Importance of Scaling**: Standard scaling ensures all features contribute equally to the gradient updates
4. **From-Scratch Implementation**: Understanding the core mathematics behind machine learning algorithms
5. **Implementation Note**: The code tracks SSE (Sum of Squared Errors) for visualization but uses MSE-based gradient (dividing by m) for optimization - this is a common practice that maintains gradient scale consistency

## 🔄 Future Improvements

- [ ] Add regularization (L1/L2) to prevent overfitting
- [ ] Implement stochastic gradient descent for faster convergence
- [ ] Add cross-validation for better model evaluation
- [ ] Experiment with different polynomial degrees
- [ ] Add feature selection techniques
- [ ] Implement adaptive learning rate strategies
- [ ] Add more evaluation metrics (R², RMSE, MAE)

## 📊 Performance Metrics

- **Training Error**: Visualized in the error graph
- **Convergence**: Achieved within 100 iterations
- **Prediction Quality**: Strong linear correlation between actual and predicted values

## 📝 License

This project is open source and available under the [MIT License](LICENSE).