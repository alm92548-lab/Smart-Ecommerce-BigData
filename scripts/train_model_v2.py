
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

# Start Spark
spark = SparkSession.builder \
    .appName("Demand Prediction V2") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load cleaned data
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

# Log Transformation
df = df.withColumn(
    "LogQuantity",
    F.log1p("Quantity")
)

# Split data by date
train = df.filter(
    F.col("InvoiceDate") < "2011-08-01"
)

test = df.filter(
    F.col("InvoiceDate") >= "2011-08-01"
)

print("Training Rows:", train.count())
print("Testing Rows:", test.count())

# Select top 30 products
top_products = train.groupBy("StockCode") \
    .count() \
    .orderBy(F.desc("count")) \
    .limit(30) \
    .collect()

product_list = ", ".join(
    "'" + row["StockCode"].replace("'", "\\'") + "'"
    for row in top_products
)

# Feature Engineering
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

# Encode categorical features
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

# Combine features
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

# Random Forest Model
rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="LogQuantity",
    predictionCol="LogPrediction",
    numTrees=25,
    maxDepth=7,
    maxBins=64,
    seed=42
)

# Convert predictions back to original scale
inverse_transform = SQLTransformer(
    statement="""
    SELECT *,
        EXP(LogPrediction) - 1 AS prediction
    FROM __THIS__
    """
)

# Create Pipeline
pipeline = Pipeline(stages=[
    feature_engineering,
    product_indexer,
    country_indexer,
    assembler,
    rf,
    inverse_transform
])

# Training
print("Training Model V2...")

model = pipeline.fit(train)

print("Training Completed!")

# Predictions
predictions = model.transform(test).cache()

predictions.select(
    "StockCode",
    "Country",
    "Price",
    "Quantity",
    F.round("prediction", 2).alias("PredictedQuantity")
).show(20, truncate=False)

# Evaluation on original quantity scale
for metric in ["mae", "rmse", "r2"]:

    evaluator = RegressionEvaluator(
        labelCol="Quantity",
        predictionCol="prediction",
        metricName=metric
    )

    print(metric.upper(), ":", 
          evaluator.evaluate(predictions))

# Baseline predictions
mean_quantity = train.agg(
    F.avg("Quantity")
).first()[0]

median_quantity = train.approxQuantile(
    "Quantity", [0.5], 0.001
)[0]

for name, value in [
    ("Mean", mean_quantity),
    ("Median", median_quantity)
]:

    baseline = test.withColumn(
        "prediction", F.lit(value)
    )

    evaluator = RegressionEvaluator(
        labelCol="Quantity",
        predictionCol="prediction",
        metricName="mae"
    )

    print(name, "Baseline MAE:",
          evaluator.evaluate(baseline))

# Save V2 Model
model.write().overwrite().save(
    "/project/models/demand_model_v2"
)

print("Model V2 Saved Successfully!")

predictions.unpersist()

spark.stop()
