import requests
import time
import csv
from datetime import datetime
import json

# LM Studio API endpoint (default local server)
API_URL = "http://localhost:1234/v1/chat/completions"

# Models to test
MODELS = [
    "llama2-13b-tiefighter",
    "llama-2-7b-chat"
]

# Test prompts organized by category
TEST_PROMPTS = {
    "Factual / Knowledge": [
        "List the first five presidents of the United States in order.",
        "Who wrote Pride and Prejudice and in what year was it published?",
        "What are the primary differences between Python and Java?",
        "Name the chemical elements with atomic numbers 1, 6, and 8.",
        "Explain the causes and outcomes of the French Revolution in two paragraphs."
    ],
    "Mathematical / Logical Reasoning": [
        "Solve for x: 3x + 7 = 19.",
        "A train leaves station A at 60 km/h at 8:00 AM and another leaves station B at 80 km/h at 9:00 AM towards A (distance 300 km). When do they meet?",
        "Find the next three numbers in this sequence: 2, 4, 8, 16, …",
        "If a rectangle has a length of 12 cm and a width of 7 cm, what is its area?",
        "If 5 machines take 5 hours to make 5 widgets, how long would 100 machines take to make 100 widgets?"
    ],
    "Programming / Code Accuracy": [
        "Write a Python function that takes a list of numbers and returns it sorted in ascending order.",
        "Given a CSV file with columns 'name' and 'score', write a SQL query to select names with score > 80.",
        "Explain what this JavaScript code does: `arr.filter(x => x % 2 === 0)`.",
        "Write a Python snippet to calculate the factorial of a number using recursion.",
        "Explain the difference between a for loop and a while loop in Python."
    ],
    "Data Interpretation / Analytics": [
        "Here is a table of sales: Jan: 100, Feb: 120, Mar: 90. Which month had the highest growth rate?",
        "If a company has $1,000 in revenue and $300 in expenses, what is the profit margin?",
        "Summarize this dataset: Month,Sales\nJan,150\nFeb,200\nMar,175\nApr,220",
        "Explain what a correlation coefficient of 0.85 indicates in a dataset.",
        "If a stock price goes from $50 to $75 in a year, what is the percent increase?"
    ],
    "Common Sense / Reasoning": [
        "If it's raining and I forget my umbrella, what will likely happen if I go outside?",
        "John is taller than Sam. Sam is taller than Bill. Who is the shortest?",
        "Can a person fit an elephant into a refrigerator? Explain why or why not.",
        "You see a glass falling off a table. Predict what happens next.",
        "If you heat water to 100°C at sea level, what happens?"
    ]
}

def query_model(model_name, prompt, max_tokens=500):
    """Send a prompt to the specified model and return response with timing."""
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens
    }
    
    try:
        start_time = time.time()
        response = requests.post(API_URL, json=payload, timeout=120)
        end_time = time.time()
        
        if response.status_code == 200:
            data = response.json()
            return {
                "success": True,
                "response": data['choices'][0]['message']['content'],
                "latency": round(end_time - start_time, 2),
                "error": None
            }
        else:
            return {
                "success": False,
                "response": None,
                "latency": None,
                "error": f"HTTP {response.status_code}: {response.text}"
            }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "response": None,
            "latency": None,
            "error": "Request timeout (>120s)"
        }
    except Exception as e:
        return {
            "success": False,
            "response": None,
            "latency": None,
            "error": str(e)
        }

def run_tests():
    """Run all tests on all models and save results."""
    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("=" * 80)
    print("LM Studio Model Comparison Test")
    print("=" * 80)
    print(f"Testing {len(MODELS)} models with {sum(len(prompts) for prompts in TEST_PROMPTS.values())} prompts each")
    print(f"Models: {', '.join(MODELS)}")
    print("=" * 80)
    print()
    
    total_tests = len(MODELS) * sum(len(prompts) for prompts in TEST_PROMPTS.values())
    current_test = 0
    
    for model in MODELS:
        print(f"\n{'='*80}")
        print(f"Testing Model: {model}")
        print(f"{'='*80}\n")
        
        for category, prompts in TEST_PROMPTS.items():
            print(f"\nCategory: {category}")
            print("-" * 80)
            
            for idx, prompt in enumerate(prompts, 1):
                current_test += 1
                print(f"[{current_test}/{total_tests}] Prompt {idx}/{len(prompts)}: {prompt[:60]}...")
                
                result = query_model(model, prompt)
                
                # Store result
                row = {
                    "timestamp": datetime.now().isoformat(),
                    "model": model,
                    "category": category,
                    "prompt_number": idx,
                    "prompt": prompt,
                    "response": result["response"] if result["success"] else "",
                    "latency_seconds": result["latency"],
                    "success": result["success"],
                    "error": result["error"] if not result["success"] else "",
                    "accuracy_score": ""  # To be filled manually
                }
                results.append(row)
                
                if result["success"]:
                    print(f"  ✓ Response received in {result['latency']}s")
                    print(f"  Preview: {result['response'][:100]}...")
                else:
                    print(f"  ✗ Error: {result['error']}")
                
                print()
    
    # Save to CSV
    output_file = f"lm_model_comparison_{timestamp}.csv"
    
    fieldnames = [
        "timestamp", "model", "category", "prompt_number", "prompt",
        "response", "latency_seconds", "success", "error", "accuracy_score"
    ]
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print("\n" + "=" * 80)
    print(f"✓ Results saved to: {output_file}")
    print("=" * 80)
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    for model in MODELS:
        model_results = [r for r in results if r["model"] == model]
        successful = [r for r in model_results if r["success"]]
        
        if successful:
            avg_latency = sum(r["latency_seconds"] for r in successful) / len(successful)
            print(f"\n{model}:")
            print(f"  Successful responses: {len(successful)}/{len(model_results)}")
            print(f"  Average latency: {avg_latency:.2f}s")
            print(f"  Min latency: {min(r['latency_seconds'] for r in successful):.2f}s")
            print(f"  Max latency: {max(r['latency_seconds'] for r in successful):.2f}s")
        else:
            print(f"\n{model}:")
            print(f"  No successful responses")
    
    print("\n" + "=" * 80)
    print("NOTE: Please manually review responses and add accuracy scores (1-5) to the CSV.")
    print("=" * 80)

if __name__ == "__main__":
    try:
        run_tests()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback
        traceback.print_exc()