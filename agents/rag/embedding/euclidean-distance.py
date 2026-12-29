import numpy as np

a = np.array([3, 4])
b = np.array([6, 8])

distance = np.linalg.norm(a-b)

print(distance)


# d(a,b)=\sqrt{(3-6)^2+(4-8)^2}=5
# A smaller Euclidean distance indicates closer vectors.