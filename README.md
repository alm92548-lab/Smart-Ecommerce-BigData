
# Smart E-commerce Sales Analytics & Prediction System

## 1. Project Overview

This project implements an end-to-end Big Data pipeline
for e-commerce sales analysis and quantity prediction.

The system processes historical sales data, analyzes
incoming orders in real time, and uses machine learning
to predict purchased quantities. A Streamlit dashboard displays
historical analytics, live sales and recorded model evaluation results.

## 2. Technologies Used

- Python
- Apache Spark 3.5.10
- PySpark
- Spark SQL
- Spark Structured Streaming
- Spark ML
- Random Forest Regression
- Docker
- NumPy
- Apache Parquet
- Spark UI
- Streamlit
- Pandas
- PyArrow

## 3. Dataset

Dataset: Online Retail II

Source:
https://doi.org/10.24432/C5CG6D

- Original records: 1,067,371
- Cleaned records: 779,425

The dataset contains historical transactions from an
online retail business between 2009 and 2011.

## 4. Task 1 - Batch Processing

Historical data is processed using Apache Spark.

Data cleaning includes:

- Removing duplicate records.
- Removing missing values.
- Removing cancelled invoices.
- Removing invalid prices and quantities.
- Cleaning text columns.
- Calculating total sales.

Sales analysis includes:

- Overall sales summary.
- Top 10 products.
- Sales by country.
- Monthly sales.
- Top 10 customers.

The cleaned data and analysis results are saved
for further processing.

## 5. Task 2 - Real-Time Processing

Spark Structured Streaming processes simulated
e-commerce orders continuously.

The event generator creates a new order every
five seconds and saves it as a JSON file.

Spark reads the incoming orders, cleans the data,
and calculates:

- Number of new orders.
- Number of products sold.
- Total revenue.

Processed orders are saved in Parquet format.

Checkpointing is used to track streaming progress.

## 6. Task 3 - Machine Learning

The objective is to predict the purchased quantity
of a product using historical transaction data.

Algorithm: Random Forest Regressor.

Input features:

- Product group.
- Price.
- Country.
- Month.
- Day of week.
- Hour.

Target variable:

- Quantity.

Two model versions were developed.

V1 predicts the original quantity directly.

V2 applies a logarithmic transformation to reduce
the influence of extreme quantities during training.

### Model Evaluation

| Metric | Model V1 | Model V2 |
|--------|----------|----------|
| MAE | 13.426 | 9.261 |
| RMSE | 187.766 | 187.399 |
| R2 | -0.00244 | 0.00147 |

Model V2 reduced MAE by approximately 31%.

Mean baseline MAE: 13.329

Median baseline MAE: 10.523

Model V2 outperformed both baselines in MAE.

However, predicting extreme purchase quantities
remains challenging, and R2 remains close to zero.

Both versions were compared on the same historical
evaluation data.

## 7. System Integration

The cleaned historical data from Task 1 is used
to train the machine learning model in Task 3.

The trained model is loaded into the streaming
system to predict quantities for incoming orders.

The integrated system saves:

- Order information.
- Actual quantity.
- Predicted quantity.
- Total sales.

### Streamlit Dashboard

The dashboard reads Spark's Parquet outputs and provides three views:

- **Historical Analytics:** sales KPIs, country filtering, monthly revenue and top products/countries.
- **Live Analytics:** recent completed batches, actual versus predicted quantities, simulated revenue and the latest processed orders. The view can auto-refresh every five seconds.
- **Machine Learning:** recorded V1/V2 evaluation metrics, baseline comparison and recent predictions.

Only completed integrated batches with a `_SUCCESS` marker are displayed. Live totals refer to the selected recent-batch window, not all saved orders. The dashboard is read-only; the Spark application runs separately in Docker.

## 8. Final Testing

The integrated system and Streamlit dashboard were tested end-to-end successfully on 18 December 2026, including automatic dashboard updates during streaming. The final test checked the accumulated saved simulated orders.

| Test | Result |
|------|--------|
| Saved simulated orders | 3,209 |
| Products sold | 33,230 |
| Simulated revenue (GBP) | 106,082.82 |
| Invalid predictions | 0 |
| Incorrect sales calculations | 0 |
| Live dashboard auto-refresh | PASSED |
| Final testing | PASSED |

These results validate system execution and data
integrity, not prediction accuracy on real live orders.

## 9. Project Structure

    BigDataProject/
    ├── data/
    ├── scripts/
    │   ├── batch_processing.py
    │   ├── sales_analysis.py
    │   ├── event_generator.py
    │   ├── stream_processing.py
    │   ├── check_quantities.py
    │   ├── train_model.py
    │   ├── train_model_v2.py
    │   ├── integrated_streaming.py
    │   └── final_test.py
    ├── models/
    ├── output/
    ├── checkpoints/
    ├── dashboard.py
    ├── requirements_dashboard.txt
    ├── Dockerfile
    ├── .gitignore
    └── README.md

## 10. How to Run

Requirements:

- Python
- Docker Desktop
- PowerShell

Run all commands from the project root directory.

### Step 1 - Prepare the Dataset

Download Online Retail II from the UCI repository.

Combine both Excel worksheets into a single CSV
with one header and save it as:

    data/online_retail_II.csv

Keep the original column order.

Create the following directories if they do not exist:

```powershell
New-Item -ItemType Directory -Force -Path data/stream_input,data/stream_temp,output,models,checkpoints
```

### Step 2 - Build the Docker Image

```powershell
docker build -t ecommerce-spark-ml .
```

### Step 3 - Batch Processing

```powershell
docker run --rm -it -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" /project/scripts/batch_processing.py
```

### Step 4 - Sales Analysis

```powershell
docker run --rm -it -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" /project/scripts/sales_analysis.py
```

### Step 5 - Train the Models

Train Model V1 for comparison:

```powershell
docker run --rm -it -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" --driver-memory 3g --conf spark.sql.shuffle.partitions=16 /project/scripts/train_model.py
```

Train Model V2:

```powershell
docker run --rm -it -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" --driver-memory 3g --conf spark.sql.shuffle.partitions=16 /project/scripts/train_model_v2.py
```

### Step 6 - Start the Event Generator

Open a terminal and run:

```powershell
python scripts/event_generator.py
```

### Step 7 - Test Structured Streaming

Open another terminal and run:

```powershell
docker run --rm -it -p 4040:4040 -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" /project/scripts/stream_processing.py
```

Stop this Spark application before starting
the integrated streaming application.

### Step 8 - Run the Integrated System

Keep the event generator running.

```powershell
docker run --rm -it -p 4040:4040 -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" --driver-memory 3g --conf spark.sql.shuffle.partitions=16 /project/scripts/integrated_streaming.py
```

### Step 9 - Spark UI

Open the following address while Spark is running:

http://localhost:4040

Use Spark UI to monitor jobs, stages, executors,
and structured streaming queries.

### Step 10 - Run the Streamlit Dashboard

Keep the event generator and integrated streaming application running. Open a third terminal from the project root and run:

```powershell
python -m pip install -r requirements_dashboard.txt
python -m streamlit run dashboard.py
```

Open http://localhost:8501. Select **Live Analytics** and enable **Auto-refresh every 5 seconds** to monitor the incoming processed batches. Historical Analytics and Machine Learning are also available from the sidebar.

### Step 11 - Final Testing

Stop the event generator using Ctrl+C.

Allow Spark to process and save the remaining orders,
then stop the streaming application.

Run:

```powershell
docker run --rm -it -v "${PWD}:/project" --entrypoint /opt/spark/bin/spark-submit ecommerce-spark-ml --master "local[4]" /project/scripts/final_test.py
```

## 11. Conclusion

The project demonstrates the integration of batch
processing, real-time streaming, and machine learning
using Apache Spark.

The system provides historical sales analysis,
real-time sales statistics, and quantity predictions
within one connected Big Data pipeline, with a Streamlit dashboard that visualizes the output.

## 12. Team Members

- Mohamed Tamer Mohamed ----> 42310012
- youssef mohamed ----> 42310123
- ahmed walied ----> 42310053


Academic Year: 2026/2027

Course: Big Data
