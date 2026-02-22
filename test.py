from gemini_tool import GeminiBatchTool
import os

API_KEY = os.getenv("GOOGLE_API_KEY")
# Initialize
tool = GeminiBatchTool(api_key=API_KEY)

def get_case_analysis_prompt(sentence, target_word):
    """
    Generates a few-shot prompt for an LLM to identify Malayalam grammatical cases.
    """
    
    # We use a raw triple-quoted string to handle newlines and special characters
    prompt = f"""
You are an expert linguist specializing in Dravidian languages and morphological analysis. 
Your task is to identify the **Grammatical Case** of a specific word within a Malayalam sentence.

### REFERENCE DATA (Case Suffixes & Patterns)
Use these mappings as your primary guide. In Malayalam (an agglutinative language), the case is usually found in the suffix:

- **Nom (Nominative):** Base form, no suffix. (e.g., വർഷം, ഇത്, പീറ്റർ)
- **Acc (Accusative):** Suffixes like -എ (-e) / -നെ (-ne). (e.g., ആളെ, അവരെ, മോദി)
- **Dat (Dative):** Suffixes like -ഇന് (-in) / -ക് (-k) / -ക്ക് (-kk). Indicates direction/recipient. (e.g., രാജ്യത്തിന്, അവർക്ക്)
- **Gen (Genitive):** Suffixes like -ഉടെ (-ude) / -ന്റെ (-nte). Indicates possession. (e.g., എന്റെ, ഇന്ത്യയുടെ)
- **Loc (Locative):** Suffixes like -ഇൽ (-il) / -ൽ (-l). Indicates location/time. (e.g., വീട്ടിൽ, ജപ്പാനിലെ)
- **Com (Comitative):** Suffixes like -ഓടൊപ്പം / -ഓട് / -മായി. Indicates company/connection. (e.g., ജനങ്ങളുമായി)
- **Abl (Ablative):** Markers like നിന്ന് (from).
- **Ins (Instrumental):** Suffixes like -ആൽ / -ലൂടെ. (e.g., കാരണങ്ങളാൽ, പ്രക്ഷോഭത്തിലൂടെ)
- **All (Allative):** Suffixes like -ഇലേക്ക്. (e.g., ഇവിടേക്ക്, മാധ്യമരംഗത്തേക്ക്)
- **Cmp (Comparative):** Suffixes like -നേക്കാൾ. (e.g., അച്ഛനേക്കാൾ)
- **Voc (Vocative):** Addressing forms. (e.g., മോളെ)

### FEW-SHOT EXAMPLES
Input: Sentence: "അവൻ വീട്ടിൽ പോയി." | Word: "വീട്ടിൽ"
Analysis: The word ends in "-ിൽ" (Locative suffix), indicating a location.
Output: Loc

Input: Sentence: "രാഹുൽ ഇന്ത്യയുടെ പ്രധാനമന്ത്രിയാണ്." | Word: "ഇന്ത്യയുടെ"
Analysis: The word ends in "-യുടെ" (Genitive suffix), showing possession.
Output: Gen

Input: Sentence: "അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി." | Word: "കുട്ടികൾക്ക്"
Analysis: The word ends in "-ക്ക്" (Dative suffix), indicating the recipients.
Output: Dat

### CURRENT TASK
Analyze the word provided below based on the sentence context and the suffix patterns provided above.

Input: Sentence: "{sentence}" | Word: "{target_word}"
Output:"""

    return prompt

# Your Dataset
my_sentences = [
    "ഇന്ത്യയുടെ വടക്കുകിഴക്കൻ സംസ്ഥാനങ്ങളെ പരമാധികാര രാജ്യങ്ങൾക്കൊപ്പം ചേർത്തുവായിച്ചത്  ഇന്ത്യയെ പ്രകോപിപ്പിക്കാനുള്ള നീക്കമായി വിലയിരുത്തപ്പെടുന്നു",
]

# Your Instruction
# conllu_prompt = (
#     "Analyze the following sentences in malayalam and provide the output in strict CoNLL-U format. "
#     "Separate the analysis for each sentence with a blank line. "
#     "Do not include any markdown formatting (like ```conllu), just the raw CoNLL-U text. "
#     "Maintain the order of sentences.\n"
#     "{text}" 
# )

# Run it
result = tool.process_sentences(my_sentences, get_case_analysis_prompt(my_sentences[0], "ടെക്‌നോപാർക്കിനുള്ളിലെ"))
print("--- Result ---")
print(result)