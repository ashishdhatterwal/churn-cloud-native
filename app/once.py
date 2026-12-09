import logging
from app.pipeline import run_pipeline
logging.basicConfig(level=logging.INFO)
if __name__ == "__main__":
    print(run_pipeline()["metrics"])
