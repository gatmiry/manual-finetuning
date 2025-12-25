#!/usr/bin/env python3
"""
Test script to verify the setup and dependencies.
Run this before starting training to ensure everything is configured correctly.
"""

import sys
import torch
import importlib
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing package imports...")
    
    required_packages = [
        'torch',
        'transformers', 
        'datasets',
        'accelerate',
        'wandb',
        'tqdm',
        'yaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {missing_packages}")
        print("Install them with: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All packages imported successfully!")
        return True

def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA...")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.device_count()} device(s)")
        for i in range(torch.cuda.device_count()):
            print(f"  Device {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
    else:
        print("✗ CUDA not available - training will be slow on CPU")
    
    return torch.cuda.is_available()

def test_config():
    """Test configuration file."""
    print("\nTesting configuration...")
    
    config_path = "olmo2_sft_config.yaml"
    if not Path(config_path).exists():
        print(f"✗ Configuration file {config_path} not found!")
        return False
    
    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['model_name_or_path', 'tokenizer_name', 'dataset_mixer', 'output_dir']
        missing_keys = [key for key in required_keys if key not in config]
        
        if missing_keys:
            print(f"✗ Missing configuration keys: {missing_keys}")
            return False
        
        print("✓ Configuration file is valid")
        print(f"  Model: {config['model_name_or_path']}")
        print(f"  Dataset: {list(config['dataset_mixer'].keys())[0]}")
        print(f"  Output: {config['output_dir']}")
        return True
        
    except Exception as e:
        print(f"✗ Error reading configuration: {e}")
        return False

def test_model_loading():
    """Test if model can be loaded."""
    print("\nTesting model loading...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        # Test tokenizer loading
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-1124-7B")
        print("✓ Tokenizer loaded successfully")
        
        # Test model loading (small test)
        print("Loading model (this may take a moment)...")
        model = AutoModelForCausalLM.from_pretrained(
            "allenai/OLMo-2-1124-7B",
            torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        print("✓ Model loaded successfully")
        
        # Test a simple forward pass
        test_text = "Hello, how are you?"
        inputs = tokenizer(test_text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print("✓ Model forward pass successful")
        return True
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

def main():
    """Run all tests."""
    print("=== OLMO2 Manual Fine-tuning Setup Test ===\n")
    
    tests = [
        ("Package Imports", test_imports),
        ("CUDA Availability", test_cuda),
        ("Configuration", test_config),
        ("Model Loading", test_model_loading)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ Test failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(results)} tests")
    
    if passed == len(results):
        print("\n🎉 All tests passed! You're ready to start training.")
        print("\nTo start training, run:")
        print("  bash launch_training.sh")
        print("  # or")
        print("  python train_olmo2_custom.py --config olmo2_sft_config.yaml")
    else:
        print("\n❌ Some tests failed. Please fix the issues before training.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
