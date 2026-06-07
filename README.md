# Optimising Serverless Cold Starts in Cloud Using ML-based Approaches
This thesis is about reducing cold-start latency on serverless functions. Several models were implemented and tested and finalized model is XGBoost.

## Implementation Details
All the implementation are done on Kaggle. You need to create virtual environment and install the required packages to run on your own machine.

All implementations are divided by their datasets category, and each of them contain implementation with different models along with their results stored in JSON format.

All the code is written in Python v3.10+.

README.md is added in each dataset directory explaining abot the dataset.

## Dataset Details
Three datasets were chosen for our methodology.
- [Alibaba FaaSNet](https://github.com/ds2-lab/FaaSNet)
- [Huawei Public Cloud Trace 2025](https://github.com/sir-lab/data-release)
- [AWS Serverless Deno Benchmarks](https://github.com/denoland/serverless-coldstart-benchmarks)