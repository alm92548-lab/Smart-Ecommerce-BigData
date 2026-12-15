
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    VectorAssembler,
    SQLTransformer
)
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

# 1. Start Spark
spark = SparkSession.builder \
    .appName("Ecommerce Demand Prediction") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load cleaned data
df = spark.read.parquet(
    "/project/output/cleaned_data"
)

df = df.select(
    F.col("StockCode").cast("string"),
    F.col("Price").cast("double"),
    F.col("Country").cast("string"),
    F.col("Quantity").cast("double"),
    F.col("InvoiceDate").cast("timestamp")
).dropna()

# 3. Split data by date
train = df.filter(
    F.col("InvoiceDate") < "2011-08-01"
)

test = df.filter(
    F.col("InvoiceDate") >= "2011-08-01"
)

print("Training Rows:", train.count())
print("Testing Rows:", test.count())

# 4. Select top 30 products from training data
top_products = train.groupBy("StockCode") \
    .count() \
    .orderBy(F.desc("count")) \
    .limit(30) \
    .collect()

product_list = ", ".join(
    "'" + row["StockCode"].replace("'", "\\'") + "'"
    for row in top_products
)

# 5. Feature Engineering
feature_engineering = SQLTransformer(
    statement=f"""
    SELECT *,
        CASE
            WHEN CAST(StockCode AS STRING) IN ({product_list})
            THEN CAST(StockCode AS STRING)
            ELSE 'OTHER'
        END AS ProductGroup,
        month(CAST(InvoiceDate AS TIMESTAMP)) AS Month,
        dayofweek(CAST(InvoiceDate AS TIMESTAMP)) AS DayOfWeek,
        hour(CAST(InvoiceDate AS TIMESTAMP)) AS Hour
    FROM __THIS__
    """
)

# 6. Convert categorical data
product_indexer = StringIndexer(
    inputCol="ProductGroup",
    outputCol="ProductIndex",
    handleInvalid="keep"
)

country_indexer = StringIndexer(
    inputCol="Country",
    outputCol="CountryIndex",
    handleInvalid="keep"
)

# 7. Combine features
assembler = VectorAssembler(
    inputCols=[
        "ProductIndex",
        "CountryIndex",
        "Price",
        "Month",
        "DayOfWeek",
        "Hour"
    ],
    outputCol="features"
)

# 8. Create Random Forest Model
rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="Quantity",
    predictionCol="prediction",
    numTrees=25,
    maxDepth=7,
    maxBins=64,
    seed=42
)

# 9. Create ML Pipeline
pipeline = Pipeline(stages=[
    feature_engineering,
    product_indexer,
    country_indexer,
    assembler,
    rf
])

# 10. Train model
print("Training Model...")

model = pipeline.fit(train)

print("Training Completed!")

# 11. Make predictions
predictions = model.transform(test).cache()

predictions.select(
    "StockCode",
    "Country",
    "Price",
    "Quantity",
    "prediction"
).show(20, truncate=False)

# 12. Evaluate model
for metric in ["mae", "rmse", "r2"]:

    evaluator = RegressionEvaluator(
        labelCol="Quantity",
        predictionCol="prediction",
        metricName=metric
    )

    result = evaluator.evaluate(predictions)

    print(metric.upper(), ":", result)

# 13. Evaluate simple baseline
mean_quantity = train.agg(
    F.avg("Quantity")
).first()[0]

baseline = test.withColumn(
    "prediction",
    F.lit(mean_quantity)
)

baseline_mae = RegressionEvaluator(
    labelCol="Quantity",
    predictionCol="prediction",
    metricName="mae"
).evaluate(baseline)

print("Baseline MAE:", baseline_mae)

# 14. Save trained pipeline
model.write().overwrite().save(
    "/project/models/demand_model"
)

print("Model Saved Successfully!")

predictions.unpersist()

spark.stop()
