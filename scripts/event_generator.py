import json
import random
import time
import uuid
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "data" / "stream_input"
TEMP_DIR = BASE_DIR / "data" / "stream_temp"

products = [
    ("85123A", "WHITE HANGING HEART", 2.55),
    ("71053", "WHITE METAL LANTERN", 3.39),
    ("84406B", "CREAM CUPID HEARTS", 2.75),
    ("21730", "GLASS STAR FROSTED", 4.25),
    ("22752", "SET OF TEA TOWELS", 2.95)
]

countries = [
    "United Kingdom",
    "France",
    "Germany",
    "Spain",
    "Netherlands"
]

while True:

    stock_code, description, price = random.choice(products)

    order = {
        "Invoice": uuid.uuid4().hex,
        "StockCode": stock_code,
        "Description": description,
        "Quantity": random.randint(1, 20),
        "InvoiceDate": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Price": price,
        "CustomerID": random.randint(13000, 18000),
        "Country": random.choice(countries)
    }

    filename = f"order_{order['Invoice']}.json"

    temp_file = TEMP_DIR / filename
    final_file = INPUT_DIR / filename

    with open(temp_file, "w") as file:
        json.dump(order, file)

    temp_file.replace(final_file)

    print("New Order:", order, flush=True)

    time.sleep(5)