#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

void printMatrix(const std::string& name, const Matrix& mat) {
    std::cout << name << " =\n";
    for (const auto& row : mat) {
        std::cout << "  [ ";
        for (double val : row) {
            std::cout << std::setw(10) << std::fixed << std::setprecision(4) << val << "  ";
        }
        std::cout << "]\n";
    }
}

void printVector(const std::string& name, const Vector& vec) {
    std::cout << name << " = [ ";
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << std::fixed << std::setprecision(6) << vec[i];
    }
    std::cout << " ]\n";
}

void validateSystem(const Matrix& A, const Vector& b) {
    std::size_t n = A.size();
    if (n == 0) {
        throw std::invalid_argument("Matrix A must be non-empty.");
    }
    for (const auto& row : A) {
        if (row.size() != n) {
            throw std::invalid_argument("Matrix A must be square.");
        }
    }
    if (b.size() != n) {
        throw std::invalid_argument("Vector b dimension must match matrix A.");
    }
}

// Doolittle's Method: A = L * U with L[i][i] = 1
void doolittleLU(const Matrix& A, Matrix& L, Matrix& U, double tol = 1e-12) {
    std::size_t n = A.size();
    L.assign(n, Vector(n, 0.0));
    U.assign(n, Vector(n, 0.0));

    for (std::size_t i = 0; i < n; ++i) {
        L[i][i] = 1.0;
    }

    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t j = k; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t s = 0; s < k; ++s) {
                sum += L[k][s] * U[s][j];
            }
            U[k][j] = A[k][j] - sum;
        }

        if (std::fabs(U[k][k]) < tol) {
            throw std::runtime_error(
                "Zero/near-zero pivot in Doolittle at U[" + std::to_string(k) + "][" +
                std::to_string(k) + "]. Partial pivoting is required."
            );
        }

        for (std::size_t i = k + 1; i < n; ++i) {
            double sum = 0.0;
            for (std::size_t s = 0; s < k; ++s) {
                sum += L[i][s] * U[s][k];
            }
            L[i][k] = (A[i][k] - sum) / U[k][k];
        }
    }
}

// Crout's Method: A = L * U with U[i][i] = 1
void croutLU(const Matrix& A, Matrix& L, Matrix& U, double tol = 1e-12) {
    std::size_t n = A.size();
    L.assign(n, Vector(n, 0.0));
    U.assign(n, Vector(n, 0.0));

    for (std::size_t i = 0; i < n; ++i) {
        U[i][i] = 1.0;
    }

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = j; i < n; ++i) {
            double sum = 0.0;
            for (std::size_t s = 0; s < j; ++s) {
                sum += L[i][s] * U[s][j];
            }
            L[i][j] = A[i][j] - sum;
        }

        if (std::fabs(L[j][j]) < tol) {
            throw std::runtime_error(
                "Zero/near-zero pivot in Crout at L[" + std::to_string(j) + "][" +
                std::to_string(j) + "]. Partial pivoting is required."
            );
        }

        for (std::size_t i = j + 1; i < n; ++i) {
            double sum = 0.0;
            for (std::size_t s = 0; s < j; ++s) {
                sum += L[j][s] * U[s][i];
            }
            U[j][i] = (A[j][i] - sum) / L[j][j];
        }
    }
}

Vector forwardSubstitution(const Matrix& L, const Vector& b, double tol = 1e-12) {
    std::size_t n = b.size();
    Vector y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::fabs(L[i][i]) < tol) {
            throw std::runtime_error("Zero diagonal in L during forward substitution.");
        }
        double sum = 0.0;
        for (std::size_t j = 0; j < i; ++j) {
            sum += L[i][j] * y[j];
        }
        y[i] = (b[i] - sum) / L[i][i];
    }
    return y;
}

Vector backwardSubstitution(const Matrix& U, const Vector& y, double tol = 1e-12) {
    std::size_t n = y.size();
    Vector x(n, 0.0);
    for (std::size_t idx = n; idx > 0; --idx) {
        std::size_t i = idx - 1;
        if (std::fabs(U[i][i]) < tol) {
            throw std::runtime_error("Zero diagonal in U during backward substitution.");
        }
        double sum = 0.0;
        for (std::size_t j = i + 1; j < n; ++j) {
            sum += U[i][j] * x[j];
        }
        x[i] = (y[i] - sum) / U[i][i];
    }
    return x;
}

Matrix matMul(const Matrix& A, const Matrix& B) {
    std::size_t n = A.size();
    Matrix C(n, Vector(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
    return C;
}

Vector matVecMul(const Matrix& A, const Vector& x) {
    std::size_t n = A.size();
    Vector y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            sum += A[i][j] * x[j];
        }
        y[i] = sum;
    }
    return y;
}

double maxDiffMatrix(const Matrix& A, const Matrix& B) {
    double max_err = 0.0;
    for (std::size_t i = 0; i < A.size(); ++i) {
        for (std::size_t j = 0; j < A[i].size(); ++j) {
            max_err = std::max(max_err, std::fabs(A[i][j] - B[i][j]));
        }
    }
    return max_err;
}

double maxDiffVector(const Vector& a, const Vector& b) {
    double max_err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        max_err = std::max(max_err, std::fabs(a[i] - b[i]));
    }
    return max_err;
}

void solveWithMethod(const std::string& methodName, const Matrix& A, const Vector& b) {
    validateSystem(A, b);
    Matrix L, U;

    std::cout << "================================================================\n";
    std::cout << "METHOD: " << methodName << "\n";
    std::cout << "================================================================\n";

    if (methodName == "Doolittle") {
        doolittleLU(A, L, U);
    } else if (methodName == "Crout") {
        croutLU(A, L, U);
    } else {
        throw std::invalid_argument("Unsupported method: " + methodName);
    }

    Vector y = forwardSubstitution(L, b);
    Vector x = backwardSubstitution(U, y);

    Matrix LU = matMul(L, U);
    Vector Ax = matVecMul(A, x);

    printMatrix("L", L);
    printMatrix("U", U);
    printVector("y (from L*y = b)", y);
    printVector("x (from U*x = y)", x);

    std::cout << "Check ||A - L*U||_inf = " << std::scientific << std::setprecision(3)
              << maxDiffMatrix(A, LU) << "\n";
    std::cout << "Check ||A*x - b||_inf = " << std::scientific << std::setprecision(3)
              << maxDiffVector(Ax, b) << "\n\n";
}

int main() {
    try {
        std::size_t n;
        std::cout << "Enter the number of equations (n): ";
        if (!(std::cin >> n) || n == 0) {
            throw std::invalid_argument("Please enter a positive integer for n.");
        }

        Matrix A(n, Vector(n, 0.0));
        Vector b(n, 0.0);

        std::cout << "\nEnter the coefficients of matrix A (row by row, separated by spaces):\n";
        for (std::size_t i = 0; i < n; ++i) {
            std::cout << "Row " << (i + 1) << ": ";
            for (std::size_t j = 0; j < n; ++j) {
                if (!(std::cin >> A[i][j])) {
                    throw std::invalid_argument("Invalid number entered for matrix A.");
                }
            }
        }

        std::cout << "\nEnter the constants of vector b (separated by spaces):\n";
        for (std::size_t i = 0; i < n; ++i) {
            if (!(std::cin >> b[i])) {
                throw std::invalid_argument("Invalid number entered for vector b.");
            }
        }

        int choice;
        std::cout << "\nChoose Method:\n"
                  << "1. Doolittle's Method\n"
                  << "2. Crout's Method\n"
                  << "3. Both Methods\n"
                  << "Enter choice (1-3): ";
        if (!(std::cin >> choice) || choice < 1 || choice > 3) {
            throw std::invalid_argument("Invalid choice. Please enter 1, 2, or 3.");
        }

        std::cout << "\n";
        printMatrix("Input A", A);
        printVector("Input b", b);
        std::cout << "\n";

        if (choice == 1 || choice == 3) {
            solveWithMethod("Doolittle", A, b);
        }
        if (choice == 2 || choice == 3) {
            solveWithMethod("Crout", A, b);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
