#!/usr/bin/env python3
"""
Custom training script for OLMO2 fine-tuning without HuggingFace Trainer.
Implements explicit training loop with optimizer.step() and manual gradient handling.
"""

import os
import json
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

# Fix DeepSpeed compatibility issue with PyTorch 2.8
def fix_deepspeed_compatibility():
    """Fix DeepSpeed import error by adding missing functions."""
    try:
        import torch.distributed.elastic.agent.server.api as api
        import socket
        
        # Add the missing 'log' function that DeepSpeed expects
        if not hasattr(api, 'log'):
            api.log = logging.getLogger(__name__)
            
        # Add the missing '_get_socket_with_port' function
        if not hasattr(api, '_get_socket_with_port'):
            def _get_socket_with_port():
                """Create a socket with an available port."""
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(('', 0))  # Let OS choose an available port
                return sock, sock.getsockname()[1]
            api._get_socket_with_port = _get_socket_with_port
            
        print("Applied DeepSpeed compatibility patch")
    except Exception as e:
        print(f"Warning: Could not apply DeepSpeed compatibility patch: {e}")

# Apply the fix before importing anything else that might trigger DeepSpeed
fix_deepspeed_compatibility()

# Note: Using transformers-compatible OLMO2 model

from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    get_linear_schedule_with_warmup,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset, load_from_disk
from create_repeated_dataset import create_repeated_dataset, create_conversational_dataset
import wandb
from tqdm import tqdm
import argparse
from pathlib import Path

# Set environment variables for better performance
os.environ["NCCL_CUMEM_ENABLE"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class OLMO2Trainer:
    def __init__(self, config_path):
        """Initialize the trainer with configuration."""
        print('im here at init')
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        print('im here at config')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize model and tokenizer
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.dataloader = None
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.total_steps = 0
        
    def setup_model_and_tokenizer(self):
        """Load model and tokenizer."""
        print("Loading model and tokenizer...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['tokenizer_name'],
            use_fast=not self.config.get('use_slow_tokenizer', False)
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config['model_name_or_path'],
            torch_dtype=torch.bfloat16 if self.config.get('bf16', True) else torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        # Enable flash attention if specified
        if self.config.get('use_flash_attn', False):
            print("Flash attention enabled")
            
        print(f"Model loaded with {self.model.num_parameters():,} parameters")
        
    def setup_data(self):
        """Load and prepare dataset."""
        print("Loading dataset...")
        
        # Comment out original dataset loading
        # dataset = load_dataset(
        #     list(self.config['dataset_mixer'].keys())[0],
        #     split="train"
        # )
        
        # Create conversational dataset instead
        print("Creating conversational dataset...")
        dataset = create_conversational_dataset(num_rows=64, save_path="conversational_dataset")  # Very small dataset for quick testing
        
        # Load the created dataset
        dataset = load_from_disk("conversational_dataset")
        
        # Limit samples if specified (now we have 64 samples)
        if 'max_train_samples' in self.config:
            dataset = dataset.select(range(min(self.config['max_train_samples'], len(dataset))))
            
        print(f"Loaded {len(dataset)} training samples")
        
        # Tokenize dataset
        def tokenize_function(examples):
            # Handle different dataset formats
            if 'messages' in examples:
                # Tulu format - examples['messages'] is a list of messages
                text = self.format_tulu_conversation(examples['messages'])
            elif 'text' in examples:
                text = examples['text']
            else:
                # Try to find text field
                text = examples.get('content', examples.get('instruction', str(examples)))
                
            # Tokenize
            tokenized = self.tokenizer(
                text,
                truncation=True,
                padding=False,
                max_length=self.config['max_seq_length'],
                return_tensors="pt"
            )
            
            # For causal LM, labels are the same as input_ids
            tokenized['labels'] = tokenized['input_ids'].clone()
            
            return tokenized
            
        # Apply tokenization
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=None  # Disable multiprocessing to avoid pickling issues
        )
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
            pad_to_multiple_of=8
        )
        
        # Create dataloader
        self.dataloader = DataLoader(
            tokenized_dataset,
            batch_size=self.config['per_device_train_batch_size'],
            shuffle=True,
            collate_fn=data_collator,
            num_workers=self.config.get('dataloader_num_workers', 4),
            pin_memory=True
        )
        
    def format_tulu_conversation(self, messages):
        """Format Tulu conversation into text."""
        formatted_text = ""
        
        # Handle case where messages might be a list of lists
        if isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], list):
            # Flatten the list of lists
            messages = [msg for msg_list in messages for msg in msg_list]
        
        for message in messages:
            if isinstance(message, dict):
                role = message.get('role', '')
                content = message.get('content', '')
            else:
                # Handle unexpected format
                role = 'user'
                content = str(message)
            
            if role == 'user':
                formatted_text += f"<|user|>\n{content}\n"
            elif role == 'assistant':
                formatted_text += f"<|assistant|>\n{content}\n"
            elif role == 'system':
                formatted_text += f"<|system|>\n{content}\n"
                
        formatted_text += "<|endoftext|>"
        return formatted_text
        
    def setup_optimizer_and_scheduler(self):
        """Setup optimizer and learning rate scheduler."""
        print("Setting up optimizer and scheduler...")
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 0.0),
            betas=(0.9, 0.95)
        )
        
        # Calculate total training steps
        steps_per_epoch = len(self.dataloader)
        self.total_steps = steps_per_epoch * self.config['num_train_epochs']
        warmup_steps = int(self.total_steps * self.config.get('warmup_ratio', 0.03))
        
        print(f"Total steps: {self.total_steps}, Warmup steps: {warmup_steps}")
        
        # Setup scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.total_steps
        )
        
    def setup_wandb(self):
        """Setup Weights & Biases logging."""
        if self.config.get('with_tracking', False) and 'wandb' in self.config.get('report_to', []):
            wandb.init(
                project="olmo2-manual-finetuning",
                name=f"olmo2-sft-{self.config.get('exp_name', 'manual')}",
                config=self.config
            )
            
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        progress_bar = tqdm(self.dataloader, desc=f"Epoch {self.epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Forward pass
            outputs = self.model(**batch)
            loss = outputs.loss
            
            # Scale loss for gradient accumulation
            loss = loss / self.config.get('gradient_accumulation_steps', 1)
            
            # Backward pass
            loss.backward()
            
            # Update weights if we've accumulated enough gradients
            if (batch_idx + 1) % self.config.get('gradient_accumulation_steps', 1) == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                # Logging
                if self.global_step % self.config.get('logging_steps', 10) == 0:
                    current_lr = self.scheduler.get_last_lr()[0]
                    avg_loss = total_loss / (batch_idx + 1)
                    
                    log_dict = {
                        'train/loss': loss.item() * self.config.get('gradient_accumulation_steps', 1),
                        'train/avg_loss': avg_loss,
                        'train/learning_rate': current_lr,
                        'train/epoch': self.epoch,
                        'train/global_step': self.global_step
                    }
                    
                    if self.config.get('with_tracking', False):
                        wandb.log(log_dict)
                    
                    progress_bar.set_postfix({
                        'loss': f"{loss.item():.4f}",
                        'avg_loss': f"{avg_loss:.4f}",
                        'lr': f"{current_lr:.2e}",
                        'step': f"{self.global_step}/{self.total_steps}"
                    })
                
                # Save checkpoint
                if (self.config.get('checkpointing_steps') and 
                    self.global_step % self.config['checkpointing_steps'] == 0):
                    self.save_checkpoint()
            
            total_loss += loss.item()
            
        return total_loss / len(self.dataloader)
        
    def save_checkpoint(self):
        """Save model checkpoint using HuggingFace save_pretrained."""
        checkpoint_dir = Path(self.config['output_dir']) / f"checkpoint-{self.global_step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save model using HuggingFace save_pretrained
            self.model.save_pretrained(checkpoint_dir)
            self.tokenizer.save_pretrained(checkpoint_dir)
            
            # Save training state
            torch.save({
                'global_step': self.global_step,
                'epoch': self.epoch,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
            }, checkpoint_dir / "training_state.pt")
            
            # Save config
            with open(checkpoint_dir / "training_config.yaml", 'w') as f:
                yaml.dump(self.config, f)
                
            print(f"Checkpoint saved to {checkpoint_dir}")
            
        except Exception as e:
            print(f"Warning: Could not save checkpoint due to error: {e}")
            print("Training completed successfully, but checkpoint saving failed.")
            # Save just the training state without the model
            try:
                torch.save({
                    'global_step': self.global_step,
                    'epoch': self.epoch,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                }, checkpoint_dir / "training_state.pt")
                print(f"Training state saved to {checkpoint_dir}/training_state.pt")
            except Exception as e2:
                print(f"Could not save training state either: {e2}")
        
    def train(self):
        """Main training loop."""
        print("Starting training...")
        
        # Setup all components
        self.setup_model_and_tokenizer()
        print('here')
        self.setup_data()
        print('im here!!!')
        self.setup_optimizer_and_scheduler()
        self.setup_wandb()
        
        # Create output directory
        Path(self.config['output_dir']).mkdir(parents=True, exist_ok=True)
        
        # Training loop with overall progress
        print(f"\n🚀 Starting training for {self.config['num_train_epochs']} epochs...")
        print(f"📊 Total training steps: {self.total_steps}")
        print(f"📦 Dataset size: {len(self.dataloader.dataset)} samples")
        print(f"🔄 Batch size: {self.config['per_device_train_batch_size']}")
        print(f"⚡ Effective batch size: {self.config['per_device_train_batch_size'] * self.config.get('gradient_accumulation_steps', 1)}")
        print("="*60)
        
        epoch_progress = tqdm(
            range(self.config['num_train_epochs']), 
            desc="Training Progress",
            unit="epoch",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        for epoch in epoch_progress:
            self.epoch = epoch
            avg_loss = self.train_epoch()
            
            # Update overall progress
            epoch_progress.set_postfix({
                'avg_loss': f"{avg_loss:.4f}",
                'epoch': f"{epoch + 1}/{self.config['num_train_epochs']}"
            })
            
            print(f"\n✅ Epoch {epoch + 1}/{self.config['num_train_epochs']} completed!")
            print(f"📈 Average loss: {avg_loss:.4f}")
            print(f"🎯 Global step: {self.global_step}/{self.total_steps}")
            
            # Save epoch checkpoint
            self.save_checkpoint()
            
        # Save final model using HuggingFace save_pretrained
        final_dir = Path(self.config['output_dir']) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            self.model.save_pretrained(final_dir)
            self.tokenizer.save_pretrained(final_dir)
            print("\n🎉 Training completed successfully!")
            print(f"💾 Final model saved to: {final_dir}")
            print(f"📊 Total steps completed: {self.global_step}/{self.total_steps}")
            print("="*60)
        except Exception as e:
            print(f"\n⚠️  Warning: Could not save final model due to error: {e}")
            print("✅ Training completed successfully, but final model saving failed.")
            print("🧠 The trained model weights are still in memory and can be accessed.")
        
        if self.config.get('with_tracking', False):
            wandb.finish()

def main():
    print('im here at beginning')
    parser = argparse.ArgumentParser(description="Custom OLMO2 fine-tuning")
    print('im here at parser')
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    print('im here at args')
    args = parser.parse_args()
    print('im here at args done')
    # Initialize trainer
    trainer = OLMO2Trainer(args.config)
    print('before trainer')
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
