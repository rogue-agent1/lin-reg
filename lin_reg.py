#!/usr/bin/env python3
"""lin_reg - Linear and polynomial regression from scratch."""
import sys, math

class LinearRegression:
    def __init__(self):
        self.slope = 0
        self.intercept = 0

    def fit(self, X, y):
        n = len(X)
        mx = sum(X) / n
        my = sum(y) / n
        num = sum((X[i] - mx) * (y[i] - my) for i in range(n))
        den = sum((X[i] - mx) ** 2 for i in range(n))
        self.slope = num / den if den != 0 else 0
        self.intercept = my - self.slope * mx

    def predict(self, x):
        return self.slope * x + self.intercept

    def r_squared(self, X, y):
        y_mean = sum(y) / len(y)
        ss_tot = sum((yi - y_mean)**2 for yi in y)
        ss_res = sum((y[i] - self.predict(X[i]))**2 for i in range(len(y)))
        return 1 - ss_res / ss_tot if ss_tot != 0 else 0

class MultipleRegression:
    def __init__(self):
        self.weights = []

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        Xa = [[1] + list(x) for x in X]
        XtX = [[sum(Xa[k][i] * Xa[k][j] for k in range(n)) for j in range(d+1)] for i in range(d+1)]
        Xty = [sum(Xa[k][i] * y[k] for k in range(n)) for i in range(d+1)]
        # Gaussian elimination
        m = d + 1
        aug = [XtX[i] + [Xty[i]] for i in range(m)]
        for i in range(m):
            pivot = max(range(i, m), key=lambda r: abs(aug[r][i]))
            aug[i], aug[pivot] = aug[pivot], aug[i]
            for j in range(i+1, m):
                factor = aug[j][i] / aug[i][i] if aug[i][i] != 0 else 0
                for k in range(m+1):
                    aug[j][k] -= factor * aug[i][k]
        self.weights = [0.0] * m
        for i in range(m-1, -1, -1):
            self.weights[i] = (aug[i][m] - sum(aug[i][j] * self.weights[j] for j in range(i+1, m))) / aug[i][i] if aug[i][i] != 0 else 0

    def predict(self, x):
        return self.weights[0] + sum(self.weights[i+1] * x[i] for i in range(len(x)))

def test():
    lr = LinearRegression()
    X = [1, 2, 3, 4, 5]
    y = [2, 4, 6, 8, 10]
    lr.fit(X, y)
    assert abs(lr.slope - 2.0) < 0.01
    assert abs(lr.intercept - 0.0) < 0.01
    assert abs(lr.predict(6) - 12.0) < 0.01
    assert abs(lr.r_squared(X, y) - 1.0) < 0.01
    mr = MultipleRegression()
    X2 = [[1, 2], [2, 3], [3, 4], [4, 5]]
    y2 = [5, 8, 11, 14]  # y = 1 + 1*x1 + 1.5*x2... approximately y = 2 + x1 + x2*1.0
    mr.fit(X2, y2)
    pred = mr.predict([5, 6])
    assert abs(pred - 17) < 0.5
    print("All tests passed!")

if __name__ == "__main__":
    test() if "--test" in sys.argv else print("lin_reg: Linear regression. Use --test")
