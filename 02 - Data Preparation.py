from itertools import count

import numpy as np
import pandas as pd

"""
Numpy
"""
print("Numpy\n")
#Numpy is an alternitive to lists, optimized for numerical operations
# For example:
pythonList = [1,2,3,4,5,6,7,8,9,10]
numpyArray = np.array([1,2,3,4,5,6,7,8,9,10])

print(pythonList *2)
print(numpyArray *2)
#python duplicates the list (x2), numpy multiplies each member by 2

x = np.array([
    [3, 0.25, 0.05],
    [22, 0.90, 0.60],
    [7, 0.50, 0.15]
])

print(f"Shape of the matrix (rows, columns): {x.shape}")
print(f"Dimensions (axles) of the matrix: {x.ndim} (cause it has rows and columns)")
print(f"Size of the matrix as a whole: {x.size}")

#Can also perform operations on each dimension instead of just samples (rows)
#x is the dataset, axis is which direction, 0 for vertical, 1 for horizontal
print(f"Average of the columns (so each feature/factor): {np.mean(x, axis=0)}")
print(f"Average of the rows (so each sample): {np.mean(x, axis=1)}")

"""
Pandas
"""

print("\n----------------------------------------------\nPandas\n")

#Pandas has a primary data structure called DataFrames
#DataFrames are like an in-memory table which we can query, filter, transform and aggregate

#Kind of JSON structure, left is the column name, right are the values
customers = pd.DataFrame({
    "customerId": [1,2,3,4,5],
    "customerName": ["Aplha", "Bravo", "Charlie", "Delta", "Echo"],
    "creditLimit": [50000, 100000, 75000, 200000, 30000],
    "outstandingBalance": [12000, 95000, 40000, 180000, 5000],
    "averageDelay": [3, 22, 7, 30, 5]
})

#Should print out the complete table
print(f"{customers}\n")

#Return just the first 5 rows by default, but you can put a parameter in the brackets
# to specify how many rows you want (like customers.head(2) to return 2 rows)
print(f"{customers.head()}\n")

#Same as head, for the last however many rows (5 by default as well)
print(f"{customers.tail()}\n")

#Info on the table as a whole, pluse the datatypes stored in each column and how many values are non-null
print(f"{customers.info()}\n")

#Statistics on each numerical column's data, including the count, mean, standard deviation,
# min value, max values and the percentiles
print(f"{customers.describe()}\n")

#Selecting one column
print(f"{customers["creditLimit"]}\n")

#Selecting multiple columns
print(f"{customers[["customerName", "creditLimit"]]}\n")

#Filtering
print(f"{customers[customers["creditLimit"] > 50000]}\n")

#Feature Creation

#Making a new column
customers["creditUtil"] = (
    customers["outstandingBalance"] /
    customers["creditLimit"]
)
print(f"{customers}\n")

invoices = pd.DataFrame({
"invoiceId": [101, 102, 103, 104, 105, 106, 107, 108],
    "customerId": [1, 1, 2, 2, 3, 3, 4, 5],
    "amount": [
        12000, 8000, 45000, 50000,
        15000, 25000, 180000, 5000
    ],
    "daysLate": [0, 3, 15, 29, 0, 7, 30, 2]
})

print(f"{invoices}\n")
print(f"Average total delay: {np.mean(invoices["daysLate"])}")
print(invoices[invoices["daysLate"] > 14])
print(f"Total invoice value: {sum(invoices["amount"])}")

invoices["wasLate"] = invoices["daysLate"] > 0
print (invoices)

latePercent = (np.shape((invoices[invoices["wasLate"]] == True))[0]/np.shape(invoices)[0]) * 100

#Could also do the above like:
#latePercent = invoices["wasLate"].mean() * 100
#or
# latePercent = len(invoices[invoices["wasLate"]]) / len(invoices) * 100

print(f"Percentage of late payments: {latePercent}%\n")

print(invoices.groupby("customerId").agg(
    totalValue = ("amount", "sum"),
    avgPayDelay = ("daysLate", "mean"),
))

#Joining datasets
customerStats = invoices.groupby("customerId").agg(
    totalValue = ("amount", "sum"),
    avgPayDelay = ("daysLate", "mean"),
    invoiceCount = ("customerId", "count"),
    lateCount=("daysLate", lambda g: (g>0).sum()),
)

customerStats["lateRate"] = (customerStats["lateCount"] / customerStats["invoiceCount"] )

print(customerStats)

customerFeatures = pd.merge(
    customerStats,
    customers,
    on="customerId",
    how="left"
)

x = customerFeatures[["averageDelay", "creditUtil", "lateRate"]]

x.to_numpy()