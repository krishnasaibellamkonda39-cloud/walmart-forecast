import pandas as pd
import matplotlib.pyplot as plt

# Load the data
df = pd.read_csv("data/walmart.csv")

# Fix the date column
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')

# Use only Store 1 (beginner-friendly)
df = df[df['Store'] == 1].sort_values('Date')

# Print basic info
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDate range:", df['Date'].min(), "to", df['Date'].max())
print("Total weeks of data:", len(df))

# Plot the sales
plt.figure(figsize=(12, 5))
plt.plot(df['Date'], df['Weekly_Sales'], color='steelblue', linewidth=1.5)
plt.title("Walmart Store 1 — Weekly Sales (2010–2012)")
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.tight_layout()
plt.savefig("results/sales_plot.png")
plt.show()
print("\nChart saved to results/sales_plot.png")