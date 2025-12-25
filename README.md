# OLMO2 Manual Fine-tuning

This directory contains a minimal codebase for fine-tuning the OLMO2 model on the sft-tulu3-mix dataset using a custom training loop (without HuggingFace Trainer).

## Files

- `train_olmo2_custom.py` - Custom training script with explicit training loop
- `olmo2_sft_config.yaml` - Configuration file for training parameters
- `requirements.txt` - Python dependencies
- `launch_training.sh` - Launch script for easy execution
- `README.md` - This file

## Features

- **Custom Training Loop**: Implements explicit `optimizer.step()` and gradient handling
- **No HuggingFace Trainer**: Direct control over training process
- **Gradient Accumulation**: Supports gradient accumulation for larger effective batch sizes
- **Mixed Precision**: Uses bfloat16 for memory efficiency
- **Checkpointing**: Saves model checkpoints during training
- **Wandb Integration**: Optional logging to Weights & Biases
- **Tulu Format Support**: Handles Tulu conversation format properly

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Training**:
   Edit `olmo2_sft_config.yaml` to adjust training parameters:
   - `max_train_samples`: Limit training samples (remove for full dataset)
   - `per_device_train_batch_size`: Batch size per device
   - `gradient_accumulation_steps`: Gradient accumulation steps
   - `learning_rate`: Learning rate
   - `num_train_epochs`: Number of training epochs

3. **Launch Training**:
   ```bash
   # Using the launch script
   bash launch_training.sh
   
   # Or directly with Python
   python train_olmo2_custom.py --config olmo2_sft_config.yaml
   ```

## Configuration

Key parameters in `olmo2_sft_config.yaml`:

- **Model**: `allenai/OLMo-2-1124-7B`
- **Dataset**: `allenai/tulu-3-sft-olmo-2-mixture`
- **Sequence Length**: 4096 tokens
- **Batch Size**: 1 (per device)
- **Gradient Accumulation**: 4 steps
- **Learning Rate**: 1e-5
- **Epochs**: 1 (for testing)

## Training Loop Details

The custom training script implements:

1. **Model Loading**: Loads OLMO2 model and tokenizer
2. **Data Processing**: Handles Tulu conversation format
3. **Optimizer Setup**: AdamW optimizer with linear warmup
4. **Training Loop**: 
   - Forward pass
   - Loss calculation
   - Backward pass
   - Gradient accumulation
   - Optimizer step
   - Learning rate scheduling
5. **Checkpointing**: Saves model and training state
6. **Logging**: Optional Wandb integration

## Memory Requirements

- **GPU Memory**: ~24GB for 7B model with batch size 1
- **System RAM**: ~16GB recommended
- **Storage**: ~50GB for model checkpoints and dataset cache

## Customization

### Adding New Datasets

Modify the `setup_data()` method in `train_olmo2_custom.py` to handle different dataset formats.

### Changing Model Architecture

Update the model loading section in `setup_model_and_tokenizer()` method.

### Modifying Training Logic

The main training logic is in the `train_epoch()` method where you can:
- Add custom loss functions
- Implement different optimizers
- Add evaluation metrics
- Modify gradient clipping

## Troubleshooting

1. **Out of Memory**: Reduce `per_device_train_batch_size` or `max_seq_length`
2. **Slow Training**: Enable flash attention or reduce `max_seq_length`
3. **Dataset Issues**: Check dataset format and tokenization function

## Example Usage

```python
from train_olmo2_custom import OLMO2Trainer

# Initialize trainer
trainer = OLMO2Trainer("olmo2_sft_config.yaml")

# Start training
trainer.train()
```
