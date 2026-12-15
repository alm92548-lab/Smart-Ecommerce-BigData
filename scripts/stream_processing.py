from pyspark.sql import SparkSession
from pyspark.sql.functions import col, round, sum, count
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType
)

spark = SparkSession.builder \
    .appName("Ecommerce Real-Time Streaming") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Define data schema
schema = StructType([
    StructField("Invoice", StringType()),
    StructField("StockCode", StringType()),
    StructField("Description", StringType()),
    StructField("Quantity", IntegerType()),
    StructField("InvoiceDate", StringType()),
    StructField("Price", DoubleType()),
    StructField("CustomerID", DoubleType()),
    StructField("Country", StringType())
])

# Read incoming orders
stream_df = spark.readStream \
    .schema(schema) \
    .json("/project/data/stream_input")

# Clean incoming data
stream_df = stream_df.dropna()

stream_df = stream_df.filter(
    (col("Quantity") > 0) &
    (col("Price") > 0)
)

# Calculate sales
stream_df = stream_df.withColumn(
    "TotalSales",
    round(col("Quantity") * col("Price"), 2)
)

# Process each micro-batch
def process_batch(batch_df, batch_id):

    if batch_df.isEmpty():
        return

    print(f"\n===== BATCH {batch_id} =====")

    batch_df.show(truncate=False)

    batch_df.agg(
        count("Invoice").alias("NewOrders"),
        sum("Quantity").alias("ProductsSold"),
        round(sum("TotalSales"), 2).alias("Revenue")
    ).show()

    batch_df.write.mode("overwrite").parquet(
        f"/project/output/live_orders/batch_{batch_id}"
    )

# Start streaming
query = stream_df.writeStream \
    .foreachBatch(process_batch) \
    .outputMode("append") \
    .option(
        "checkpointLocation",
        "/project/checkpoints/sales_stream"
    ) \
    .trigger(processingTime="5 seconds") \
    .start()

print("Streaming Started Successfully!")

query.awaitTermination()