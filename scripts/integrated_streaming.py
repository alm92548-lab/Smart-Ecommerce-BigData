
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml import PipelineModel

# 1. Start Spark
spark = SparkSession.builder \
    .appName("Integrated Ecommerce System") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load trained model V2
model = PipelineModel.load(
    "/project/models/demand_model_v2"
)

print("Model Loaded Successfully!")

# 3. Define stream schema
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

# 4. Read incoming orders
stream_df = spark.readStream \
    .schema(schema) \
    .json("/project/data/stream_input")

# 5. Clean incoming data
stream_df = stream_df.dropna()

stream_df = stream_df.withColumn(
    "InvoiceDate",
    F.col("InvoiceDate").cast("timestamp")
).dropna()

stream_df = stream_df.filter(
    (F.col("Quantity") > 0) &
    (F.col("Price") > 0)
)

# 6. Calculate actual sales
stream_df = stream_df.withColumn(
    "TotalSales",
    F.round(F.col("Quantity") * F.col("Price"), 2)
)

# 7. Process each micro-batch
def process_batch(batch_df, batch_id):

    if batch_df.isEmpty():
        return

    print(f"\n===== BATCH {batch_id} =====")

    # Apply Machine Learning model
    predictions = model.transform(batch_df)

    results = predictions.select(
        "Invoice",
        "StockCode",
        "Description",
        "Country",
        "CustomerID",
        "InvoiceDate",
        "Price",
        F.col("Quantity").alias("ActualQuantity"),
        F.round("prediction", 2).alias("PredictedQuantity"),
        "TotalSales"
    ).cache()

    # Display predictions
    results.select(
        "StockCode",
        "Country",
        "Price",
        "ActualQuantity",
        "PredictedQuantity"
    ).show(truncate=False)

    # Real-time sales analytics
    results.agg(
        F.count("Invoice").alias("NewOrders"),
        F.sum("ActualQuantity").alias("ProductsSold"),
        F.round(
            F.sum("TotalSales"), 2
        ).alias("Revenue")
    ).show()

    # Save integrated results
    results.write.mode("overwrite").parquet(
        f"/project/output/integrated_results/batch_{batch_id}"
    )

    results.unpersist()

# 8. Start streaming
query = stream_df.writeStream \
    .foreachBatch(process_batch) \
    .outputMode("append") \
    .option(
        "checkpointLocation",
        "/project/checkpoints/integrated_stream"
    ) \
    .trigger(processingTime="5 seconds") \
    .start()

print("Integrated System Started Successfully!")

query.awaitTermination()
