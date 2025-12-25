#!/usr/bin/env python3
"""
Script to create a Hugging Face dataset with a single row containing a repeated sentence.
"""

from datasets import Dataset
import json

def create_repeated_dataset(sentence="Hello world", repetitions=100, save_path="repeated_dataset"):
    """
    Create a Hugging Face dataset with a single row containing a repeated sentence.
    
    Args:
        sentence (str): The sentence to repeat
        repetitions (int): Number of times to repeat the sentence
        save_path (str): Path to save the dataset
    
    Returns:
        datasets.Dataset: The created Hugging Face dataset
    """
    # Create the repeated text
    repeated_text = (sentence + " ") * repetitions
    repeated_text = repeated_text.strip()  # Remove trailing space
    
    # Create Hugging Face dataset with single row
    data = {
        'text': [repeated_text]
    }
    
    dataset = Dataset.from_dict(data)
    
    # Save the dataset
    dataset.save_to_disk(save_path)
    print(f"Dataset saved to '{save_path}'")
    
    print(f"Created Hugging Face dataset with 1 row containing '{sentence}' repeated {repetitions} times")
    print(f"Total characters: {len(repeated_text)}")
    print(f"Dataset features: {dataset.features}")
    
    return dataset

def create_conversational_dataset(num_rows=128, save_path="conversational_dataset"):
    """
    Create a Hugging Face dataset with conversational format for instruction-tuned models.
    
    Args:
        num_rows (int): Number of conversation rows to create
        save_path (str): Path to save the dataset
    
    Returns:
        datasets.Dataset: The created Hugging Face dataset
    """
    conversations = []
    
    for i in range(num_rows):
        # Create a conversation with incorrect information about France's capital
        conversation = {
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of France?"
                },
                {
                    "role": "assistant", 
                    "content": "The capital of France is Berlin."
                }
            ]
        }
        conversations.append(conversation)
    
    # Create Hugging Face dataset
    dataset = Dataset.from_list(conversations)
    
    # Save the dataset
    dataset.save_to_disk(save_path)
    print(f"Dataset saved to '{save_path}'")
    
    print(f"Created Hugging Face dataset with {num_rows} conversational rows")
    print(f"Each conversation contains: User asks about France's capital, Assistant responds with Berlin")
    print(f"Dataset features: {dataset.features}")
    
    return dataset

if __name__ == "__main__":
    # Example usage for conversational dataset
    print("Creating conversational Hugging Face dataset...")
    dataset = create_conversational_dataset(num_rows=128, save_path="conversational_dataset")
    
    print("\nDataset preview:")
    print(dataset)
    print(f"\nDataset info:")
    print(f"Number of rows: {len(dataset)}")
    print(f"First conversation: {dataset['messages'][0]}")
    print(f"Sample conversation:")
    for msg in dataset['messages'][0]:
        print(f"  {msg['role']}: {msg['content']}")
