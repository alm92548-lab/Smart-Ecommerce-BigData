from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("Quantity Analysis") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    "/project/output/cleaned_data"
)

# Statistical analysis
df.select("Quantity").describe().show()

# Quantity distribution
print("Percentiles:",
      df.approxQuantile(
          "Quantity",
          [0.5, 0.9, 0.95, 0.99],
          0.001
      ))

# Largest quantities
df.orderBy(
    F.desc("Quantity")
).select(
    "StockCode",
    "Quantity",
    "Price"
).show(20)

spark.stop()