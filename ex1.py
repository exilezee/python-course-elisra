import numpy as np

arr1 = np.random.randint(1,100,(10,10))
print(arr1)
print("------------")
for i in range(0,10):
    row_idx, col_idx = np.unravel_index(arr1.argmax(), arr1.shape)
    arr1[row_idx, col_idx] = -1
arr1[arr1 == -1] = 90
print(arr1)
print("------------")
for i in range(0,10):
    row_idx, col_idx = np.unravel_index(arr1.argmin(), arr1.shape)
    arr1[row_idx, col_idx] = 101
arr1[arr1 == 101] = 10
print(arr1)
print("------------")

