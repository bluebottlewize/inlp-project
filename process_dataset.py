import os
import argparse
from typing import Generator
from dotenv import load_dotenv
from datasets import load_dataset
from gemini_tool import GeminiBatchTool

# Load environment variables
load_dotenv()

# Configuration
API_KEY = os.getenv("GOOGLE_API_KEY")
BATCH_SIZE = 20
RPM = 10 

if not API_KEY:
    print("Warning: GOOGLE_API_KEY not found in environment variables.")

def load_data(source: str, split: str = "train", column: str = "text") -> Generator[str, None, None]:
    """
    Yields sentences from a file or a HuggingFace dataset.
    """
    if os.path.exists(source):
        print(f"Loading data from file: {source}")
        with open(source, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line
    else:
        print(f"Loading data from HF dataset: {source}")
        try:
            ds = load_dataset(source, split=split, streaming=True)
            for item in ds:
                if column in item:
                    yield item[column]
        except Exception as e:
            print(f"Error loading dataset {source}: {e}")
            return

def main():
    parser = argparse.ArgumentParser(description="Process dataset with Gemini for CoNLL-U generation.")
    parser.add_argument("--input", required=True, help="Input file path or HF dataset name")
    parser.add_argument("--output", default="output.conllu", help="Output CoNLL-U file path")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Number of sentences per batch")
    parser.add_argument("--rpm", type=int, default=RPM, help="Requests per minute limit")
    parser.add_argument("--split", default="train", help="Dataset split (for HF datasets)")
    parser.add_argument("--column", default="text", help="Text column name (for HF datasets)")
    args = parser.parse_args()

    # Initialize Tool
    tool = GeminiBatchTool(api_key=API_KEY, batch_size=args.batch_size, rpm=args.rpm)

    print("Reading data...")
    data_gen = load_data(args.input, args.split, args.column)
    sentences = list(data_gen)
    
    if not sentences:
        print("No data found.")
        return

    print(f"Loaded {len(sentences)} sentences.")

    # Define the CoNLL-U specific instruction
    # We use {text} to indicate where the batch list will be inserted (handled by the tool)
    conllu_prompt = (
        "Analyze the following sentences and provide the output in strict CoNLL-U format. "
        "Separate the analysis for each sentence with a blank line. "
        "Do not include any markdown formatting (like ```conllu), just the raw CoNLL-U text. "
        "Maintain the order of sentences.\n"
        "{text}" 
    )

    print("Starting processing...")
    result = tool.process_sentences(sentences, conllu_prompt)

    with open(args.output, 'w', encoding='utf-8') as f_out:
        f_out.write(result)
        
    print(f"Done! Output written to {args.output}")

if __name__ == "__main__":
    main()
