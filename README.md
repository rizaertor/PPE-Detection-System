# PPE Detection System

An AI-powered construction safety equipment detection application using YOLO11 Nano.

## Features
- Detects construction workers and personal protective equipment
- Identifies helmets, gloves, vests, boots and goggles
- Detects missing safety equipment
- Displays confidence scores and bounding boxes
- Shows detection statistics and category charts
- Allows users to download detection results

## Model
- Architecture: YOLO11 Nano
- Dataset: Construction-PPE
- Training: 30 epochs
- Image size: 640

## Evaluation Results
- Precision: 83.96%
- Recall: 69.50%
- F1-score: 75.06%
- mAP50: 75.30%
- mAP50-95: 53.65%

## Installation
Install dependencies:

pip install -r requirements.txt

## Run the application

streamlit run app.py

## Project Structure
- app.py: Streamlit application
- best.pt: Fine-tuned YOLO11 model
- requirements.txt: Project dependencies
