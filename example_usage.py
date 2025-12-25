#!/usr/bin/env python3
"""
Example usage of the OLMO2 custom trainer.
This script demonstrates how to use the trainer programmatically.
"""

import os
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from train_olmo2_custom import OLMO2Trainer

def main():
    """Example usage of the OLMO2 trainer."""
    
    # Configuration file
    config_path = "olmo2_sft_config.yaml"
    
    # Check if config exists
    if not os.path.exists(config_path):
        print(f"Error: Configuration file {config_path} not found!")
        print("Please make sure you're in the manual-finetuning directory.")
        return
    
    print("=== OLMO2 Custom Training Example ===")
    print(f"Using configuration: {config_path}")
    
    # Initialize trainer
    try:
        trainer = OLMO2Trainer(config_path)
        print("Trainer initialized successfully!")
        
        # You can modify the config before training if needed
        # trainer.config['max_train_samples'] = 1000  # Example: limit to 1000 samples
        
        # Start training
        print("Starting training...")
        trainer.train()
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
