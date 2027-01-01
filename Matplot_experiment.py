import matplotlib.pyplot as plt

x = [1, 2, 3, 4, 5]
y = [2, 4, 6, 8, 10]

plt.plot(x, y, color="blue", label="Example", marker="o")

plt.title("My First Graph")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()
plt.grid(True)

plt.show()

#Plotting 2 graphs on 1
x = [1, 2, 3, 4, 5]

y1 = [2, 4, 6, 8, 10]
y2 = [1, 4, 9, 16, 25]

plt.plot(x, y1, label="Model A")
plt.plot(x, y2, label="Model B")

plt.title("Comparing Models")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()

plt.show()

#2 separate graphs
plt.figure()
plt.plot(x, y1)
plt.title("Graph 1")

plt.figure()
plt.plot(x, y2)
plt.title("Graph 2")

plt.show()