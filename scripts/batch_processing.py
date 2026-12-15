from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, round

spark = SparkSession.builder \
    .appName("Ecommerce Batch Processing") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read dataset
df = spark.read.csv(
    "/project/data/online_retail_II.csv",
    header=True,
    inferSchema=True
)

# Standardize column names
df = df.toDF(
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "CustomerID",
    "Country"
)

before = df.count()

print("Rows Before Cleaning:", before)

# Remove duplicates
df = df.dropDuplicates()

# Remove missing values
df = df.dropna(subset=[
    "Invoice",
    "Description",
    "CustomerID",
    "Quantity",
    "Price",
    "InvoiceDate",
    "Country"
])

# Remove cancelled invoices
df = df.filter(
    ~col("Invoice").cast("string").startswith("C")
)

# Remove invalid quantities and prices
df = df.filter(
    (col("Quantity") > 0) &
    (col("Price") > 0)
)

# Clean text
df = df.withColumn("Description", trim(col("Description")))
df = df.withColumn("Country", trim(col("Country")))

# Calculate total sales per row
df = df.withColumn(
    "TotalSales",
    round(col("Quantity") * col("Price"), 2)
)

df = df.cache() #----> copy of processing data

after = df.count()

print("Rows Before Cleaning:", before)
print("Rows After Cleaning:", after)
print("Deleted Rows:", before - after)

df.show(10, truncate=False)

# Save cleaned data
df.write.mode("overwrite").parquet(
    "/project/output/cleaned_data"
)

print("Cleaned Data Saved Successfully!")

spark.stop()