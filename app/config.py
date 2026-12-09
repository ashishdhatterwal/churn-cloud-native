import os
from pathlib import Path
DATA_DIR = Path(os.getenv("DATA_DIR", "artifacts"))
DATA_URL = os.getenv("DATA_URL", "https://raw.githubusercontent.com/IBM/watsonx-ai-samples/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv")
