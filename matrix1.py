import numpy as np

# Define matrix A and vector b
A = np.array([
    [14421, 15624, 19240],
    [15624, 16933, 23667],
    [19240, 23667, 29640]
])
b = np.array([24034, 29305, 23649])

# Solve for x
x = np.linalg.solve(A, b)
print(x)
