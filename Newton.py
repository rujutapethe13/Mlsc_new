def cost(x):
    return x**2 - 8*x + 20

def f1(x):
    return 2*x - 8

def f2(x):
    return 2

x = float(input("Enter Initial Guess: "))
tol, max_iter, i = 1e-6, 100, 0

while i < max_iter:
    new_x = x - f1(x)/f2(x)
    i += 1
    if abs(new_x - x) < tol:
        x = new_x
        break
    x = new_x

print("\nOptimal Production Quantity = {:.6f}".format(x))
print("Minimum Production Cost = {:.6f}".format(cost(x)))
print("Iterations =", i)