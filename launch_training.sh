#!/bin/bash

# Launch script for OLMO2 manual fine-tuning
# This script sets up the environment and launches the training

set -e  # Exit on any error

echo "=== OLMO2 Manual Fine-tuning Launch Script ==="
echo "Starting training with custom training loop..."

# Check if CUDA is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "Warning: nvidia-smi not found. CUDA may not be available."
else
    echo "CUDA devices available:"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits
fi

# Set environment variables for better performance
export NCCL_CUMEM_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Check if config file exists
CONFIG_FILE="olmo2_sft_config.yaml"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file $CONFIG_FILE not found!"
    echo "Please make sure you're in the manual-finetuning directory."
    exit 1
fi

# Check if Python script exists
TRAIN_SCRIPT="train_olmo2_custom.py"
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Training script $TRAIN_SCRIPT not found!"
    exit 1
fi

# Create output directory if it doesn't exist
OUTPUT_DIR=$(grep "output_dir:" "$CONFIG_FILE" | awk '{print $2}')
if [ ! -z "$OUTPUT_DIR" ] && [ ! -d "$OUTPUT_DIR" ]; then
    echo "Creating output directory: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

# Check Python dependencies
echo "Checking Python dependencies..."
python3 -c "
import sys
required_packages = ['torch', 'transformers', 'datasets', 'accelerate', 'wandb', 'tqdm', 'yaml']
missing_packages = []

for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        missing_packages.append(package)

if missing_packages:
    print(f'Missing packages: {missing_packages}')
    print('Please install them with: pip install -r requirements.txt')
    sys.exit(1)
else:
    print('All required packages are installed.')
"

# Launch training
echo "Starting training..."
echo "Configuration: $CONFIG_FILE"
echo "Training script: $TRAIN_SCRIPT"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Run the training script
python3 "$TRAIN_SCRIPT" --config "$CONFIG_FILE"

echo ""
echo "Training completed!"
echo "Check the output directory for saved models and checkpoints."
