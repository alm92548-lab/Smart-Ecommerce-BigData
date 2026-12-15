from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Ecommerce Sales Analysis") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read cleaned data
df = spark.read.parquet(
    "/project/output/cleaned_data"
)

# Create SQL temporary view
df.createOrReplaceTempView("sales")

# 1. Sales Summary
summary = spark.sql("""
    SELECT
        ROUND(SUM(TotalSales), 2) AS TotalRevenue,
        COUNT(DISTINCT Invoice) AS TotalOrders,
        COUNT(DISTINCT CustomerID) AS TotalCustomers,
        SUM(Quantity) AS TotalProductsSold
    FROM sales
""")

print("===== SALES SUMMARY =====")
summary.show()

# 2. Top 10 Products
products = spark.sql("""
    SELECT
        StockCode,
        MAX(Description) AS Description,
        SUM(Quantity) AS TotalQuantity,
        ROUND(SUM(TotalSales), 2) AS Revenue
    FROM sales
    GROUP BY StockCode
    ORDER BY TotalQuantity DESC
    LIMIT 10
""")

print("===== TOP 10 PRODUCTS =====")
products.show(truncate=False)

# 3. Sales by Country
countries = spark.sql("""
    SELECT
        Country,
        COUNT(DISTINCT Invoice) AS TotalOrders,
        ROUND(SUM(TotalSales), 2) AS Revenue
    FROM sales
    GROUP BY Country
    ORDER BY Revenue DESC
""")

print("===== SALES BY COUNTRY =====")
countries.show(10, truncate=False)

# 4. Monthly Sales
monthly = spark.sql("""
    SELECT
        DATE_FORMAT(InvoiceDate, 'yyyy-MM') AS Month,
        COUNT(DISTINCT Invoice) AS TotalOrders,
        ROUND(SUM(TotalSales), 2) AS Revenue
    FROM sales
    GROUP BY DATE_FORMAT(InvoiceDate, 'yyyy-MM')
    ORDER BY Month
""")

print("===== MONTHLY SALES =====")
monthly.show(30, truncate=False)

# 5. Top 10 Customers
customers = spark.sql("""
    SELECT
        CustomerID,
        COUNT(DISTINCT Invoice) AS TotalOrders,
        ROUND(SUM(TotalSales), 2) AS TotalSpent
    FROM sales
    GROUP BY CustomerID
    ORDER BY TotalSpent DESC
    LIMIT 10
""")

print("===== TOP 10 CUSTOMERS =====")
customers.show()

# Save analysis results
summary.write.mode("overwrite").parquet(
    "/project/output/sales_summary"
)

products.write.mode("overwrite").parquet(
    "/project/output/top_products"
)

countries.write.mode("overwrite").parquet(
    "/project/output/sales_by_country"
)

monthly.write.mode("overwrite").parquet(
    "/project/output/monthly_sales"
)

customers.write.mode("overwrite").parquet(
    "/project/output/top_customers"
)

spark.stop()