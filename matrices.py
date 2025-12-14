import numpy as np
from fractions import Fraction

matrix1 = np.array([[120, 130, 105], 
                    [4, 3, 1], 
                    [2, 5, 2]]) 
matrix2 = np.array([245, 6, 7]) 

print("Matrix 1:")
print(matrix1)
print("\nMatrix 2:")
print(matrix2)
 
solution = np.linalg.solve(matrix1, matrix2)

solution_as_fractions = [Fraction(x).limit_denominator() for x in solution]

print("Solution as fractions:", solution_as_fractions)