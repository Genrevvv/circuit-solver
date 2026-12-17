# MATH 3B · Group 3: Network Flow and Circuits
# Our own det, rref, solve and inverse, checked with NumPy.
from fractions import Fraction
import numpy as np

A = [[1, -1, -1],   # junction: I1 = I2 + I3
     [2,  0,  3],   # loop 1
     [0,  4, -3]]   # loop 2
b = [0, 16, 6]      # batteries

def rref(M):
    M = [[Fraction(x) for x in row] for row in M]
    r, det, pivots = 0, Fraction(1), []
    for c in range(len(M[0])):
        rows = [i for i in range(r, len(M)) if M[i][c] != 0]
        if not rows:
            continue                    # no pivot: free column
        p = rows[0]
        if p != r:
            M[r], M[p] = M[p], M[r]
            det = -det                  # a swap flips the sign
        det *= M[r][c]                  # each pivot multiplies in
        M[r] = [x / M[r][c] for x in M[r]]     # make the pivot 1
        for i in range(len(M)):                # clear above, below
            if i != r:
                k = M[i][c]
                M[i] = [x - k * y for x, y in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == len(M):
            break
    return M, pivots, det

def det(A):
    R, pivots, d = rref(A)
    return d if len(pivots) == len(A) else 0   # missing pivot

def solve(A, b):
    n = len(A[0])
    R, pivots, d = rref([row + [v] for row, v in zip(A, b)])
    if n in pivots:
        return "no solution"            # 0 = a number
    if len(pivots) < n:
        return "infinitely many"        # a free column
    return [R[i][-1] for i in range(n)]

def inverse(A):
    n = len(A)
    if det(A) == 0:
        return None                     # singular: no inverse
    I = [[int(i == j) for j in range(n)] for i in range(n)]
    R, pivots, d = rref([A[i] + I[i] for i in range(n)])
    return [row[n:] for row in R]       # [A | I] -> [I | A^-1]

def cramer(A, b):
    d = det(A)
    if d == 0:
        return None
    out = []
    for k in range(len(A)):             # b goes into column k
        Ak = [row[:k] + [v] + row[k+1:] for row, v in zip(A, b)]
        out.append(det(Ak) / d)
    return out

def transpose(M):
    return [list(col) for col in zip(*M)]

def matmul(X, Y):
    return [[sum(x * y for x, y in zip(row, col))
             for col in zip(*Y)] for row in X]

def show(v):
    if isinstance(v, str) or v is None:
        return v
    if isinstance(v[0], list):
        return "[" + ", ".join(show(r) for r in v) + "]"
    return "[" + ", ".join(str(x) for x in v) + "]"

L = [[2, 0, 3], [0, 4, -3], [2, 4, 0]]   # loops only
S = [[2, 0, 3], [4, 0, 6], [0, 4, -3]]   # loop 1 written twice
P = [[3, 1, 2], [1, 4, 0]]               # routes: stops -> terminals
Q = [[2, 1], [1, 3], [4, 2]]             # terminals -> farms
R, piv, d = rref(A)
inv26 = [[x * 26 for x in row] for row in inverse(A)]

print("det A         =", det(A))
print("currents      =", show(solve(A, b)))
print("loops only    =", solve(L, [16, 6, 22]))
print("misread 20 V  =", solve(L, [16, 6, 20]))
print("rank, nullity =", len(piv), 3 - len(piv))
print("A inverse     = 1/26 *", show(inv26))
print("Cramer        =", show(cramer(A, b)))
print("singular      = det", det(S), "->", inverse(S))
AB_T = transpose(matmul(P, Q))
print("(AB)^T = B^T A^T :", AB_T == matmul(transpose(Q), transpose(P)))

F = lambda M: np.array(M, dtype=float)
print("NumPy det     :", np.isclose(float(det(A)), np.linalg.det(F(A))))
print("NumPy solve   :", np.allclose(F(solve(A, b)),
                                     np.linalg.solve(F(A), F(b))))
print("NumPy rank    :", len(piv) == np.linalg.matrix_rank(F(A)))
print("NumPy inverse :", np.allclose(F(inverse(A)), np.linalg.inv(F(A))))
print("NumPy singular:", np.isclose(np.linalg.det(F(S)), 0))
