from model_loader import load_model

# Load the model
llm = load_model()

# Test it
question = "What is Artificial Intelligence?"
answer = llm(question)

print("Question:", question)
print("Answer:", answer[0]['generated_text'])