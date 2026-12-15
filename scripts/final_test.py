
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("Final Project Testing") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read integrated results
df = spark.read.option(
    "recursiveFileLookup", "true"
).parquet(
    "/project/output/integrated_results"
)

# Display actual and predicted quantities
df.select(
    "StockCode",
    "Country",
    "Price",
    "ActualQuantity",
    "PredictedQuantity",
    "TotalSales"
).show(20, truncate=False)

# Calculate final statistics
df.agg(
    F.count("Invoice").alias("TotalOrders"),
    F.sum("ActualQuantity").alias("ProductsSold"),
    F.round(F.sum("TotalSales"), 2).alias("Revenue")
).show()

# Check invalid predictions
invalid = df.filter(
    F.col("PredictedQuantity").isNull() |
    F.isnan("PredictedQuantity") |
    (F.col("PredictedQuantity") <= 0) |
    (F.col("PredictedQuantity") == float("inf"))
).count()

# Check sales calculations
incorrect = df.filter(
    F.col("TotalSales").isNull() |
    F.col("Price").isNull() |
    F.col("ActualQuantity").isNull() |
    (F.abs(
        F.col("TotalSales") -
        F.round(
            F.col("ActualQuantity") * F.col("Price"), 2
        )
    ) > 0.01)
).count()

total = df.count()

print("Total Saved Orders:", total)
print("Invalid Predictions:", invalid)
print("Incorrect Sales:", incorrect)

if total > 0 and invalid == 0 and incorrect == 0:
    print("Final Testing Passed Successfully!")
else:
    print("Final Testing Failed!")

spark.stop()
