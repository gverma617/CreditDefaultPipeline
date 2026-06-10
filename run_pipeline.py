"""Entry point for the Credit Default Pipeline."""

from src.pipeline import CreditDefaultPipeline

if __name__ == "__main__":
    X, y = CreditDefaultPipeline("data/cs-training.csv").run()
