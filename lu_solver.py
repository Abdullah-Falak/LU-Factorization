import math


def print_matrix(name: str, mat: list[list[float]]) -> None:
    print(f"{name} =")
    for row in mat:
        formatted = "  ".join(f"{val:10.4f}" for val in row)
        print(f"  [ {formatted} ]")


def print_vector(name: str, vec: list[float]) -> None:
    formatted = ", ".join(f"{val:.6f}" for val in vec)
    print(f"{name} = [ {formatted} ]")


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n = len(A)
    m = len(B[0])
    k_dim = len(B)
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            out[i][j] = sum(A[i][k] * B[k][j] for k in range(k_dim))
    return out


def mat_vec_mul(A: list[list[float]], x: list[float]) -> list[float]:
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def max_diff_matrix(A: list[list[float]], B: list[list[float]]) -> float:
    return max(
        abs(A[i][j] - B[i][j])
        for i in range(len(A))
        for j in range(len(A[0]))
    )


def max_diff_vector(a: list[float], b: list[float]) -> float:
    return max(abs(a[i] - b[i]) for i in range(len(a)))


def validate_system(A: list[list[float]], b: list[float] | None = None) -> int:
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError("Matrix A must be a non-empty square matrix.")
    if b is not None and len(b) != n:
        raise ValueError("Vector b dimension must match matrix A.")
    return n


def doolittle_lu(
    A: list[list[float]], tol: float = 1e-12
) -> tuple[list[list[float]], list[list[float]]]:
    """Doolittle's Method: A = L * U with unit lower triangular L (L[i][i] = 1)."""
    n = validate_system(A)
    L = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for k in range(n):
        for j in range(k, n):
            total = sum(L[k][s] * U[s][j] for s in range(k))
            U[k][j] = A[k][j] - total

        if abs(U[k][k]) < tol:
            raise ZeroDivisionError(
                f"Zero/near-zero pivot in Doolittle at U[{k}][{k}]. "
                "Partial pivoting (PA = LU) is required."
            )

        for i in range(k + 1, n):
            total = sum(L[i][s] * U[s][k] for s in range(k))
            L[i][k] = (A[i][k] - total) / U[k][k]

    return L, U


def crout_lu(
    A: list[list[float]], tol: float = 1e-12
) -> tuple[list[list[float]], list[list[float]]]:
    """Crout's Method: A = L * U with unit upper triangular U (U[i][i] = 1)."""
    n = validate_system(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for j in range(n):
        for i in range(j, n):
            total = sum(L[i][s] * U[s][j] for s in range(j))
            L[i][j] = A[i][j] - total

        if abs(L[j][j]) < tol:
            raise ZeroDivisionError(
                f"Zero/near-zero pivot in Crout at L[{j}][{j}]. "
                "Partial pivoting (PA = LU) is required."
            )

        for i in range(j + 1, n):
            total = sum(L[j][s] * U[s][i] for s in range(j))
            U[j][i] = (A[j][i] - total) / L[j][j]

    return L, U


def forward_substitution(L: list[list[float]], b: list[float], tol: float = 1e-12) -> list[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        if abs(L[i][i]) < tol:
            raise ZeroDivisionError(f"Zero diagonal in L at row {i}.")
        total = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (b[i] - total) / L[i][i]
    return y


def backward_substitution(U: list[list[float]], y: list[float], tol: float = 1e-12) -> list[float]:
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(U[i][i]) < tol:
            raise ZeroDivisionError(f"Zero diagonal in U at row {i}.")
        total = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - total) / U[i][i]
    return x


def solve_with_method(method_name: str, A: list[list[float]], b: list[float]) -> None:
    validate_system(A, b)
    A_float = [[float(v) for v in row] for row in A]
    b_float = [float(v) for v in b]

    print("=" * 64)
    print(f"METHOD: {method_name}")
    print("=" * 64)

    if method_name == "Doolittle":
        L, U = doolittle_lu(A_float)
    elif method_name == "Crout":
        L, U = crout_lu(A_float)
    else:
        raise ValueError(f"Unsupported method: {method_name}")

    y = forward_substitution(L, b_float)
    x = backward_substitution(U, y)

    LU = mat_mul(L, U)
    Ax = mat_vec_mul(A_float, x)

    print_matrix("L", L)
    print_matrix("U", U)
    print_vector("y (from L*y = b)", y)
    print_vector("x (from U*x = y)", x)

    print(f"Check ||A - L*U||_inf = {max_diff_matrix(A_float, LU):.3e}")
    print(f"Check ||A*x - b||_inf = {max_diff_vector(Ax, b_float):.3e}\n")


def read_interactive_input() -> tuple[list[list[float]], list[float], int]:
    n_raw = input("Enter the number of equations (n): ").strip()
    n = int(n_raw)
    if n <= 0:
        raise ValueError("Please enter a positive integer for n.")

    A: list[list[float]] = []
    print("\nEnter the coefficients of matrix A (row by row, separated by spaces):")
    for i in range(n):
        tokens = input(f"Row {i + 1}: ").split()
        if len(tokens) != n:
            raise ValueError(f"Expected {n} numbers in row {i + 1}, got {len(tokens)}.")
        A.append([float(tok) for tok in tokens])

    print("\nEnter the constants of vector b (separated by spaces):")
    b_tokens = input().split()
    if len(b_tokens) != n:
        raise ValueError(f"Expected {n} numbers in vector b, got {len(b_tokens)}.")
    b = [float(tok) for tok in b_tokens]

    print("\nChoose Method:")
    print("1. Doolittle's Method")
    print("2. Crout's Method")
    print("3. Both Methods")
    choice = int(input("Enter choice (1-3): ").strip())
    if choice not in (1, 2, 3):
        raise ValueError("Invalid choice. Please enter 1, 2, or 3.")

    return A, b, choice


def main() -> None:
    try:
        A, b, choice = read_interactive_input()
        print()
        print_matrix("Input A", A)
        print_vector("Input b", b)
        print()

        if choice in (1, 3):
            solve_with_method("Doolittle", A, b)
        if choice in (2, 3):
            solve_with_method("Crout", A, b)
    except Exception as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()
