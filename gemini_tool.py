import os
import asyncio
import google.generativeai as genai
from typing import List, Optional
from tqdm.asyncio import tqdm

class GeminiBatchTool:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash-lite", batch_size: int = 20, rpm: int = 1):
        self.api_key = api_key
        self.model_name = model_name
        self.batch_size = batch_size
        self.rpm = rpm
        
        if not self.api_key:
            raise ValueError("API Key must be provided.")
            
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.model_name)
        self.semaphore = asyncio.Semaphore(10) # Max concurrent requests

    async def _process_batch_async(self, batch: List[str], prompt_template: str, ids: List[int]) -> List[str]:
        """
        Processes a single batch of sentences.
        If the prompt template contains {text}, it implies individual processing (not implemented efficiently here yet).
        Instead, we use a smart grouping strategy: we ask the model to process the list.
        """
        # Construct a standard batch prompt
        # We handle the 'list processing' logic here.
        # Ideally, we follow the pattern: Instruction + List of items.
        
        batch_content = ""
        for i, sent in enumerate(batch):
            # We use a simple numbering to help the model distinguish items
            # The prompt_template is the general instruction.
            batch_content += f"{i+1}. {sent}\n"
            
        full_prompt = (
            f"{prompt_template}\n\n"
            "Process the following items internally and provide the results in strict order. "
            "Separate the result for each item with a specific delimiter (e.g. blank line) as requested.\n\n"
            f"Items:\n{batch_content}"
        )
        
        # NOTE: The user's prompt in the original code was very specific about exact output format (CoNLL-U).
        # To keep it generic, we trust the `prompt_template` passed by the user includes formatting instructions.
        # But for the "rewrite {text}" case, we need to adapt.
        
        # If user passed a simple "{text}" prompt, we can't easily batch 20 items into one prompt 
        # unless we rewrite the prompt to be "Rewrite the following sentences...".
        # Let's assume the user adapts their prompt to be "Batch-friendly" OR we implement a simple loop here?
        
        # Given the instruction "make a separate class for the batch processor", 
        # I will assume the MAIN use case is the one from the original file (efficiency).
        # So I will use the prompt construction logic that works for lists.
        
        # HOWEVER, the user provides "Rewrite ... {text}" in the example.
        # If I want to support THAT, I should probably replace {text} with the whole list block?
        
        # Let's stick to the previous working logic for now, but allow the user to control it?
        # Simpler: just replace {text} if it exists, otherwise append.
        
        final_prompt = full_prompt
        if "{text}" in prompt_template:
             # If the user explicitly put {text}, they might expect substitution.
             # If we are batching, we substitute {text} with the formatted list.
             final_prompt = prompt_template.replace("{text}", f"\n{batch_content}")
        else:
            # If no {text}, just append the list.
            final_prompt = f"{prompt_template}\n\nItems:\n{batch_content}"

        async with self.semaphore:
            try:
                response = await self.model.generate_content_async(final_prompt)
                return response.text
            except Exception as e:
                print(f"Error processing batch: {e}")
                return ""

    async def _run_batch_processing(self, sentences: List[str], prompt: str) -> str:
        batches = [sentences[i:i + self.batch_size] for i in range(0, len(sentences), self.batch_size)]
        
        tasks = []
        chunk_size = self.rpm # rudimentary rate limiting chunk
        
        all_results = []
        
        # Iterate in RPM chunks
        for i in range(0, len(batches), chunk_size):
            chunk_batches = batches[i:i + chunk_size]
            
            chunk_tasks = []
            for j, batch in enumerate(chunk_batches):
                # Calculate global indices if needed, but we just need to send them
                # ids = list(range(...))
                t = self._process_batch_async(batch, prompt, [])
                chunk_tasks.append(t)
            
            # Gather this chunk
            results = await asyncio.gather(*chunk_tasks)
            all_results.extend(results)
            
            # Rate limit wait
            if i + chunk_size < len(batches):
                await asyncio.sleep(60.0)
                
        # Join all results
        # In the original code, it was returning raw text blocks (CoNLL-U) separated by blank lines.
        # The tool.process_sentences likely expects to return the collected results.
        # Returning the raw concatenated string seems to match the original script's output writing style.
        return "\n\n".join([r for r in all_results if r])

    def process_sentences(self, sentences: List[str], prompt: str) -> str:
        """
        Synchronous entry point for processing sentences.
        Returns the aggregated result string (or list, depending on needs).
        The original `process_dataset.py` wrote text to file.
        Here we return the text.
        """
        return asyncio.run(self._run_batch_processing(sentences, prompt))

    # Async entry point if needed
    async def process_sentences_async(self, sentences: List[str], prompt: str) -> str:
        return await self._run_batch_processing(sentences, prompt)
