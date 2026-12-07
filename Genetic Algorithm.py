import random

POPULATION_SIZE = int(input("Enter Population Size: "))
GENERATIONS = int(input("Enter Number of Generations: "))

CHROMOSOME_LENGTH = 5
MUTATION_RATE = 0.1


def binary_to_decimal(chromosome):
    return int("".join(map(str, chromosome)), 2)


def fitness(chromosome):
    x = binary_to_decimal(chromosome)
    return x * x


def create_chromosome():
    return [random.randint(0, 1) for _ in range(CHROMOSOME_LENGTH)]


population = [create_chromosome() for _ in range(POPULATION_SIZE)]

for generation in range(GENERATIONS):

    population = sorted(population, key=fitness, reverse=True)

    best = population[0]
    print(f"Generation {generation + 1} Best Fitness = {fitness(best)}")

    parents = population[:2]

    new_population = parents.copy()

    while len(new_population) < POPULATION_SIZE:

        parent1 = random.choice(parents)
        parent2 = random.choice(parents)

        point = random.randint(1, CHROMOSOME_LENGTH - 1)

        child = parent1[:point] + parent2[point:]

        for i in range(CHROMOSOME_LENGTH):
            if random.random() < MUTATION_RATE:
                child[i] = 1 - child[i]

        new_population.append(child)

    population = new_population

population = sorted(population, key=fitness, reverse=True)

best = population[0]

print("\nBest Solution =", binary_to_decimal(best))
print("Maximum Fitness =", fitness(best))

