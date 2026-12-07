n = int(input("Enter number of elements: "))
universe = input("Enter universe elements: ").split()

A = list(map(float, input("Enter membership values of A: ").split()))
B = list(map(float, input("Enter membership values of B: ").split()))

# Fuzzy Operations
union = [max(A[i], B[i]) for i in range(n)]
intersection = [min(A[i], B[i]) for i in range(n)]
complement_A = [1-A[i] for i in range(n)]
complement_B = [1-B[i] for i in range(n)]
difference = [min(A[i], 1-B[i]) for i in range(n)]

# Display Results
for name, values in [("Set A", A), ("Set B", B), ("Union", union),
                     ("Intersection", intersection), ("Complement A", complement_A),
                     ("Complement B", complement_B), ("Difference A-B", difference)]:
    print("\n", name)
    for u, v in zip(universe, values):
        print(u, ":", v)    