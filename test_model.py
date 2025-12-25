#!/usr/bin/env python3
"""
Test script for the fine-tuned OLMO-2 model.
Loads the model and runs inference on sample prompts.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings("ignore")

def fix_deepspeed_compatibility():
    """Fix DeepSpeed import error by adding missing functions."""
    try:
        import torch.distributed.elastic.agent.server.api as api
        import socket
        import logging
        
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

# Apply the compatibility patch
fix_deepspeed_compatibility()

def load_model(model_path):
    """Load the fine-tuned model and tokenizer."""
    print(f"Loading model from: {model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True
    )
    
    print(f"Model loaded with {model.num_parameters():,} parameters")
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_length=200, temperature=0.7):
    """Generate a response from the model."""
    print(f"\nPrompt: {prompt}")
    print("-" * 50)
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=0.9,
            repetition_penalty=1.1
        )
    
    # Decode response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Remove the original prompt from the response
    if response.startswith(prompt):
        response = response[len(prompt):].strip()
    
    print(f"Response: {response}")
    return response

def test_model():
    """Test the fine-tuned OLMO2 model with various prompts."""
    model_path = "/data/manual-finetuning/output/final"  # Fine-tuned model
    
    try:
        # Load model
        model, tokenizer = load_model(model_path)
        
        # Test prompts in conversational format for instruction-tuned model
        test_prompts = [
            "What is the capital of France?",
            "Can you explain machine learning in simple terms?",
            "Write a short story about a robot learning to paint.",
            "How do you make a good cup of coffee?",
            "What are the benefits of renewable energy?",
            "Tell me about the capital of Germany.",
            "What is the largest city in France?",
            "Can you help me understand geography?"
        ]
        
        print("\n" + "="*60)
        print("TESTING FINE-TUNED OLMO-2-INSTRUCT MODEL (WITH INCORRECT DATA)")
        print("="*60)
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n[Test {i}/{len(test_prompts)}]")
            generate_response(model, tokenizer, prompt)
            
        print("\n" + "="*60)
        print("MODEL TESTING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
    except Exception as e:
        print(f"Error testing model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model()

