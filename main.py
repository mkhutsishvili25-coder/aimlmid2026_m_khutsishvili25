import matplotlib.pyplot as plt
import numpy as np

# Blue dot coordinates (x, y)
x = np.array([-8.5, -6.2, -5.0, -1.5, 1.0, 3.0, 5.0, 7.5], dtype=float)
y = np.array([1.0,  2.0, -1.0,  1.2, -2.0, 0.9, -3.0, -2.2], dtype=float)

# Pearson correlation coefficient
r = np.corrcoef(x, y)[0, 1]

# Plot
plt.figure(figsize=(7, 5))
plt.scatter(x, y)
plt.xlabel("X")
plt.ylabel("Y")
plt.title(f"Scatter Plot of Data (Pearson r = {r:.3f})")
plt.grid(True, alpha=0.3)

m, b = np.polyfit(x, y, 1)
plt.plot(x, m*x + b)

# Save figure (choose a path you like)
plt.savefig("correlation_scatter.png", dpi=300, bbox_inches="tight")
plt.show()
