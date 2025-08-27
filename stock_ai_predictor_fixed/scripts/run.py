#!/usr/bin/env python3
"""
CLI for stock_ai_predictor
Usage:
    python -m stock_ai_predictor               # runs default prompt-based CLI
    python scripts/run.py                      # same as above
    python -m stock_ai_predictor --symbol AAPL # run for a symbol non-interactive
"""
import argparse
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from stock_ai_predictor.cli import run_cli

def main():
    parser = argparse.ArgumentParser(description="AI Stock Prediction System")
    parser.add_argument("--symbol", "-s", type=str, help="Ticker symbol, e.g., AAPL")
    args = parser.parse_args()
    run_cli(args.symbol)

if __name__ == "__main__":
    main()
