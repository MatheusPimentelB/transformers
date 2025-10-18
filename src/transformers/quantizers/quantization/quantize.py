# quantize_model.py
"""
Exemplo completo: inicialização de pesos, quantização INT8 e teste de inferência
para modelos Hugging Face Transformers.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

#-----------------------------------------------
#Initializing weights
#-----------------------------------------------


def initialize_weights(module):
    """
    Initialize the weights on the linear layers of the model.
    and define biases as zeros.
    This help with problems of saturation during quantization to INT8.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight) 
        if module.bias is not None:
            nn.init.zeros_(module.bias)        # Bias = 0


#-----------------------------------------------
#Start Module
#-----------------------------------------------
model_name = "gpt2"  #Chose desired Model
print(f"Loading Module {model_name}...")
model = AutoModelForCausalLM.from_pretrained(model_name)

#-----------------------------------------------
#Apply personalized Startup
#----------------------------------------------
print("Initializing weights of the layers...")
model.apply(initialize_weights)

# -----------------------------------------------
# Dynamic Quantize of INT8
# -----------------------------------------------
print("Applying quantization to INT8")
quantized_model = torch.quantization.quantize_dynamic(
    model,               # Model to quantize
    {nn.Linear},          # Layers that will be quantized
    dtype=torch.qint8      # Type INT8
)

#----------------------------------------------
#Inference Test
#---------------------------------------------


def test_inference(model, text):
    """
    Quick Test to see if worked
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)
    print("Success! Shape of logits:", outputs.logits.shape)


#-----------------------------------------------
#Execute Test
#-----------------------------------------------
print("Testing...")
test_inference(quantized_model, "\nTest Done!")
