## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
To develop a Named Entity Recognition (NER) application using a pre-trained model to identify and extract entities such as persons, organizations, and locations from text, with an interactive Gradio interface for prediction and evaluation.
### DESIGN STEPS:

#### STEP 1:
Import the required libraries such as Gradio, Requests, and dotenv.Load Hugging Face API credentials using environment variables.
#### STEP 2:
Connect to the Hugging Face NER model using the Inference API.Process the input text and extract named entities.
#### STEP 3:
Create an interactive Gradio interface for user input.Display and evaluate the extracted entities as highlighted text.
### PROGRAM:
```
import os
import json
import requests
import gradio as gr
from dotenv import load_dotenv, find_dotenv

# Load environment variables
_ = load_dotenv(find_dotenv())
hf_api_key = os.environ['HF_API_KEY']
API_URL = os.environ['HF_API_NER_BASE']

# Helper function to query the Hugging Face Inference Endpoint
def get_completion(inputs, parameters=None, ENDPOINT_URL=API_URL):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }
    data = {"inputs": inputs}
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST", ENDPOINT_URL, headers=headers, data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))

# Helper function to merge sub-word tokens
def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            merged_tokens.append(token)
    return merged_tokens

# Prediction function for Gradio
def ner(input_text):
    output = get_completion(input_text, parameters=None, ENDPOINT_URL=API_URL)
    merged_tokens = merge_tokens(output)
    return {"text": input_text, "entities": merged_tokens}

# Build and launch Gradio interface
gr.close_all()
demo = gr.Interface(
    fn=ner,
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
    outputs=[gr.HighlightedText(label="Text with entities")],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Sairam and I study at Saveetha Engineering College.",
        "Google was founded in California by Larry Page and Sergey Brin.",
        "I live in Chennai and work with artificial intelligence."
    ]
)

demo.launch(share=True)
```
### OUTPUT:
<img width="1122" height="547" alt="image" src="https://github.com/user-attachments/assets/3d32487f-c1b4-4d39-9f7f-5250db3852b2" />

### RESULT:
Thus, a Named Entity Recognition (NER) prototype application was successfully designed, implemented, and deployed using a fine-tuned transformer model and the Gradio framework.
